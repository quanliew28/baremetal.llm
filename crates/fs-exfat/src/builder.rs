//! Deterministic exFAT image builder shared by host tests and `tools/mkdisk`.
//!
//! Emits the metadata regions (main + backup boot regions, FAT, Allocation
//! Bitmap, Up-case Table and directory clusters) through a caller-supplied
//! writer and returns where each file's data must be placed. It never writes
//! file contents itself, so a sparse test device can represent a > 4 GiB file
//! without allocating it.

use crate::dir::set_checksum;
use crate::upcase::{table_checksum, UpCase};
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const SECTOR: u64 = 512;
const FAT_OFFSET: u32 = 24;
const FAT_COUNT: u8 = 1;
const MAX_CLUSTER_SHIFT: u32 = 25;
const MAX_CLUSTER_COUNT: u32 = 0xFFFF_FFF5;
const EOC: u32 = 0xFFFF_FFFF;
const ENTRY_FILE: u8 = 0x85;
const ENTRY_BITMAP: u8 = 0x81;
const ENTRY_UPCASE: u8 = 0x82;
const ENTRY_STREAM: u8 = 0xC0;
const ENTRY_NAME: u8 = 0xC1;
const ATTR_DIRECTORY: u16 = 0x10;
const ATTR_ARCHIVE: u16 = 0x20;
const UPCASE_CHARS: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct FileSpec<'a> {
    pub path: &'a str,
    pub size: u64,
    /// True to place the file's clusters every other cluster with a FAT chain.
    pub fragmented: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltFile {
    pub path: String,
    pub offset: u64,
    pub size: u64,
    pub first_cluster: u32,
    pub clusters: u32,
    pub contiguous: bool,
    /// Cluster stride in the image: 1 for contiguous files, 2 for `fragmented`.
    pub cluster_stride: u32,
}

#[derive(Clone, Debug)]
pub struct BuiltImage {
    pub size_bytes: u64,
    pub volume_length: u64,
    pub sectors_per_cluster_shift: u8,
    pub cluster_bytes: u32,
    pub total_clusters: u32,
    pub free_clusters: u32,
    pub data_offset: u64,
    pub fat_offset: u32,
    pub fat_length: u32,
    pub cluster_heap_offset: u32,
    pub bitmap_first_cluster: u32,
    pub upcase_first_cluster: u32,
    pub root_first_cluster: u32,
    pub files: Vec<BuiltFile>,
}

#[derive(Debug)]
pub enum BuildError<E> {
    Invalid(&'static str),
    Write(E),
}

fn invalid<E>(message: &'static str) -> BuildError<E> {
    BuildError::Invalid(message)
}

pub fn default_spc_shift(total_bytes: u64) -> u8 {
    if total_bytes <= 4 * 1024 * 1024 {
        0
    } else if total_bytes <= 64 * 1024 * 1024 {
        3
    } else if total_bytes <= 512 * 1024 * 1024 {
        5
    } else {
        6
    }
}

struct FilePlan {
    size: u64,
    fragmented: bool,
    first_cluster: u32,
    clusters: u32,
    no_fat_chain: bool,
}

struct DirNode {
    children: BTreeMap<String, Node>,
    first_cluster: u32,
    clusters: u32,
}

enum Node {
    Dir(DirNode),
    File(FilePlan),
}

impl DirNode {
    fn new() -> Self {
        Self {
            children: BTreeMap::new(),
            first_cluster: 0,
            clusters: 0,
        }
    }
}

struct Allocator {
    next: u64,
    last_cluster: u32,
    bitmap: Vec<u8>,
    fat_entries: Vec<(u32, u32)>,
}

impl Allocator {
    fn mark(&mut self, cluster: u32) -> Result<(), &'static str> {
        if cluster < 2 || cluster > self.last_cluster {
            return Err("cluster allocation out of range");
        }
        let index = (cluster - 2) as usize;
        self.bitmap[index / 8] |= 1 << (index % 8);
        Ok(())
    }

    fn set_fat(&mut self, cluster: u32, value: u32) {
        self.fat_entries.push((cluster, value));
    }

    fn alloc_contiguous(&mut self, count: u32) -> Result<u32, &'static str> {
        if count == 0 {
            return Ok(0);
        }
        let end = self.next + u64::from(count) - 1;
        if end > u64::from(self.last_cluster) {
            return Err("image too small for files");
        }
        let start = self.next as u32;
        for i in 0..count {
            self.mark(start + i)?;
        }
        self.next = end + 1;
        Ok(start)
    }

    fn alloc_fat_chain(&mut self, count: u32) -> Result<u32, &'static str> {
        let start = self.alloc_contiguous(count)?;
        for i in 0..count {
            let cluster = start + i;
            let value = if i + 1 == count { EOC } else { cluster + 1 };
            self.set_fat(cluster, value);
        }
        Ok(start)
    }

    fn alloc_fragmented(&mut self, count: u32) -> Result<u32, &'static str> {
        if count == 0 {
            return Ok(0);
        }
        let end = self.next + u64::from(count - 1) * 2;
        if end > u64::from(self.last_cluster) {
            return Err("image too small for fragmented file");
        }
        let start = self.next as u32;
        for i in 0..count {
            let cluster = start + i * 2;
            self.mark(cluster)?;
            let value = if i + 1 == count { EOC } else { cluster + 2 };
            self.set_fat(cluster, value);
        }
        self.next = end + 2;
        Ok(start)
    }
}

fn validate_component(name: &str) -> Result<(), &'static str> {
    if name.is_empty() || name == "." || name == ".." {
        return Err("bad guest path component");
    }
    for ch in name.chars() {
        if ch.is_ascii() {
            if !(ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-')) {
                return Err("bad ASCII character in guest path");
            }
        } else if ch.is_control() {
            return Err("control character in guest path");
        }
    }
    let units = name.encode_utf16().count();
    if units == 0 || units > 255 {
        return Err("guest path component too long");
    }
    Ok(())
}

pub fn validate_guest_path(path: &str) -> Result<(), &'static str> {
    if path.is_empty() {
        return Err("empty guest path");
    }
    for component in path.split('/') {
        validate_component(component)?;
    }
    Ok(())
}

fn insert_file(
    root: &mut DirNode,
    guest: &str,
    size: u64,
    fragmented: bool,
) -> Result<(), &'static str> {
    let components: Vec<&str> = guest.split('/').collect();
    let last_index = components.len() - 1;
    let mut dir = root;
    for (index, component) in components.into_iter().enumerate() {
        if index == last_index {
            if dir.children.contains_key(component) {
                return Err("duplicate guest path");
            }
            dir.children.insert(
                String::from(component),
                Node::File(FilePlan {
                    size,
                    fragmented,
                    first_cluster: 0,
                    clusters: 0,
                    no_fat_chain: false,
                }),
            );
            return Ok(());
        }
        let entry = dir
            .children
            .entry(String::from(component))
            .or_insert_with(|| Node::Dir(DirNode::new()));
        match entry {
            Node::Dir(child) => dir = child,
            Node::File(_) => return Err("guest path component is both file and directory"),
        }
    }
    Err("empty guest path")
}

fn name_slots(name: &str) -> u64 {
    let units = name.encode_utf16().count();
    2 + units.div_ceil(15) as u64
}

fn plan_dir_clusters(
    node: &mut DirNode,
    is_root: bool,
    cluster_bytes: u64,
) -> Result<(), &'static str> {
    let mut slots = if is_root { 2u64 } else { 0 };
    for name in node.children.keys() {
        slots += name_slots(name);
    }
    let bytes_needed = slots
        .checked_mul(32)
        .ok_or("directory entry count overflow")?;
    let clusters = bytes_needed.div_ceil(cluster_bytes).max(1) as u32;
    node.clusters = clusters;
    for child in node.children.values_mut() {
        if let Node::Dir(dir) = child {
            plan_dir_clusters(dir, false, cluster_bytes)?;
        }
    }
    Ok(())
}

fn allocate_tree(
    node: &mut DirNode,
    allocator: &mut Allocator,
    cluster_bytes: u64,
) -> Result<(), &'static str> {
    for child in node.children.values_mut() {
        match child {
            Node::Dir(dir) => {
                let first = allocator.alloc_fat_chain(dir.clusters)?;
                dir.first_cluster = first;
                allocate_tree(dir, allocator, cluster_bytes)?;
            }
            Node::File(file) => {
                if file.size == 0 {
                    file.first_cluster = 0;
                    file.clusters = 0;
                    file.no_fat_chain = false;
                } else {
                    let count = u32::try_from(file.size.div_ceil(cluster_bytes))
                        .map_err(|_| "image too small for files")?;
                    file.clusters = count;
                    if file.fragmented {
                        file.first_cluster = allocator.alloc_fragmented(count)?;
                        file.no_fat_chain = false;
                    } else {
                        file.first_cluster = allocator.alloc_contiguous(count)?;
                        file.no_fat_chain = true;
                    }
                }
            }
        }
    }
    Ok(())
}

fn upcase_table() -> Vec<u16> {
    let mut table = vec![0u16; UPCASE_CHARS];
    for (index, slot) in table.iter_mut().enumerate() {
        let c = index as u16;
        *slot = if (u16::from(b'a')..=u16::from(b'z')).contains(&c) {
            c - 32
        } else {
            c
        };
    }
    table
}

fn push_u16(target: &mut [u8], at: usize, value: u16) {
    target[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn push_u32(target: &mut [u8], at: usize, value: u32) {
    target[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn push_u64(target: &mut [u8], at: usize, value: u64) {
    target[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn upcase_checksum_bytes(table: &[u16]) -> (Vec<u8>, u32) {
    // The table must reach all 65536 units (macOS calls a shorter one too
    // small): `FFFF n` says that the next `n` map to themselves.
    let rest = [0xffff, (0x1_0000 - table.len()) as u16];
    let mut bytes = Vec::with_capacity((table.len() + rest.len()) * 2);
    for unit in table.iter().chain(&rest) {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    let checksum = table_checksum(&bytes);
    (bytes, checksum)
}

fn bitmap_entry(first_cluster: u32, data_length: u64) -> [u8; 32] {
    let mut raw = [0u8; 32];
    raw[0] = ENTRY_BITMAP;
    raw[1] = 0;
    push_u32(&mut raw, 20, first_cluster);
    push_u64(&mut raw, 24, data_length);
    raw
}

fn upcase_entry(first_cluster: u32, data_length: u64, checksum: u32) -> [u8; 32] {
    let mut raw = [0u8; 32];
    raw[0] = ENTRY_UPCASE;
    push_u32(&mut raw, 4, checksum);
    push_u32(&mut raw, 20, first_cluster);
    push_u64(&mut raw, 24, data_length);
    raw
}

fn file_entry_set(
    name: &str,
    upcase: &UpCase,
    is_dir: bool,
    first_cluster: u32,
    data_length: u64,
    no_fat_chain: bool,
) -> Vec<[u8; 32]> {
    let units: Vec<u16> = name.encode_utf16().collect();
    let name_entries = units.len().div_ceil(15);
    let secondary_count = 1 + name_entries;
    let mut entries = Vec::with_capacity(1 + secondary_count);
    let mut primary = [0u8; 32];
    primary[0] = ENTRY_FILE;
    primary[1] = secondary_count as u8;
    push_u16(
        &mut primary,
        4,
        if is_dir { ATTR_DIRECTORY } else { ATTR_ARCHIVE },
    );
    entries.push(primary);

    let mut stream = [0u8; 32];
    stream[0] = ENTRY_STREAM;
    stream[1] = 0x01 | if no_fat_chain { 0x02 } else { 0 };
    stream[3] = units.len() as u8;
    push_u16(&mut stream, 4, upcase.name_hash(&units));
    push_u64(&mut stream, 8, data_length);
    push_u32(&mut stream, 20, first_cluster);
    push_u64(&mut stream, 24, data_length);
    entries.push(stream);

    for entry_index in 0..name_entries {
        let mut raw = [0u8; 32];
        raw[0] = ENTRY_NAME;
        raw[1] = 0;
        for slot in 0..15 {
            let index = entry_index * 15 + slot;
            let value = if index < units.len() {
                units[index]
            } else if index == units.len() {
                0x0000
            } else {
                0xFFFF
            };
            push_u16(&mut raw, 2 + slot * 2, value);
        }
        entries.push(raw);
    }
    let checksum = set_checksum(&entries);
    push_u16(&mut entries[0], 2, checksum);
    entries
}

struct WriteContext<'a> {
    upcase: &'a UpCase,
    upcase_checksum: u32,
    bitmap_first: u32,
    bitmap_length: u64,
    upcase_first: u32,
    upcase_length: u64,
    cluster_bytes: usize,
    data_offset: u64,
}

fn write_dir<F, E>(
    node: &DirNode,
    is_root: bool,
    ctx: &WriteContext<'_>,
    write: &mut F,
) -> Result<(), BuildError<E>>
where
    F: FnMut(u64, &[u8]) -> Result<(), E>,
{
    let cluster_bytes = ctx.cluster_bytes;
    let mut buffer = vec![0u8; node.clusters as usize * cluster_bytes];
    let mut cursor = 0usize;
    let mut push = |entry: &[u8; 32]| -> Result<(), BuildError<E>> {
        if cursor + 32 > buffer.len() {
            return Err(invalid("directory entries overflow"));
        }
        buffer[cursor..cursor + 32].copy_from_slice(entry);
        cursor += 32;
        Ok(())
    };
    if is_root {
        push(&bitmap_entry(ctx.bitmap_first, ctx.bitmap_length))?;
        push(&upcase_entry(
            ctx.upcase_first,
            ctx.upcase_length,
            ctx.upcase_checksum,
        ))?;
    }
    for (name, child) in node.children.iter() {
        match child {
            Node::Dir(dir) => {
                let data_length = u64::from(dir.clusters) * cluster_bytes as u64;
                for entry in file_entry_set(
                    name,
                    ctx.upcase,
                    true,
                    dir.first_cluster,
                    data_length,
                    false,
                ) {
                    push(&entry)?;
                }
            }
            Node::File(file) => {
                for entry in file_entry_set(
                    name,
                    ctx.upcase,
                    false,
                    file.first_cluster,
                    file.size,
                    file.no_fat_chain,
                ) {
                    push(&entry)?;
                }
            }
        }
    }
    let offset = ctx.data_offset + u64::from(node.first_cluster - 2) * cluster_bytes as u64;
    write(offset, &buffer).map_err(BuildError::Write)?;
    for child in node.children.values() {
        if let Node::Dir(dir) = child {
            write_dir(dir, false, ctx, write)?;
        }
    }
    Ok(())
}

fn collect_files(
    node: &DirNode,
    prefix: &str,
    cluster_bytes: u64,
    data_offset: u64,
    out: &mut Vec<BuiltFile>,
) {
    for (name, child) in node.children.iter() {
        let path = if prefix.is_empty() {
            String::from(name.as_str())
        } else {
            let mut joined = String::from(prefix);
            joined.push('/');
            joined.push_str(name);
            joined
        };
        match child {
            Node::Dir(dir) => collect_files(dir, &path, cluster_bytes, data_offset, out),
            Node::File(file) => {
                let offset = if file.clusters == 0 {
                    data_offset
                } else {
                    data_offset + u64::from(file.first_cluster - 2) * cluster_bytes
                };
                out.push(BuiltFile {
                    path,
                    offset,
                    size: file.size,
                    first_cluster: file.first_cluster,
                    clusters: file.clusters,
                    contiguous: !file.fragmented,
                    cluster_stride: if file.fragmented && file.clusters > 0 {
                        2
                    } else {
                        1
                    },
                });
            }
        }
    }
}

/// Build metadata for an exFAT volume of `total_bytes` bytes.
pub fn build<F, E>(
    total_bytes: u64,
    spc_shift: Option<u8>,
    files: &[FileSpec],
    mut write: F,
) -> Result<BuiltImage, BuildError<E>>
where
    F: FnMut(u64, &[u8]) -> Result<(), E>,
{
    if total_bytes == 0 || !total_bytes.is_multiple_of(SECTOR) {
        return Err(invalid("image size must be a non-zero multiple of 512"));
    }
    let total_sectors = total_bytes / SECTOR;
    let spc_shift = spc_shift.unwrap_or_else(|| default_spc_shift(total_bytes));
    let cluster_shift = 9u32 + u32::from(spc_shift);
    if cluster_shift > MAX_CLUSTER_SHIFT {
        return Err(invalid("cluster size exceeds 32 MiB"));
    }
    let sectors_per_cluster = 1u64 << spc_shift;
    let cluster_bytes = SECTOR * sectors_per_cluster;

    let mut root = DirNode::new();
    for spec in files {
        validate_guest_path(spec.path).map_err(BuildError::Invalid)?;
        insert_file(&mut root, spec.path, spec.size, spec.fragmented)
            .map_err(BuildError::Invalid)?;
    }
    plan_dir_clusters(&mut root, true, cluster_bytes).map_err(BuildError::Invalid)?;

    // Solve FatLength / ClusterCount iteratively.
    let mut fat_length = 1u64;
    let mut heap_offset = u64::from(FAT_OFFSET) + fat_length;
    if total_sectors <= heap_offset {
        return Err(invalid("image too small for exFAT metadata"));
    }
    let mut cluster_count = (total_sectors - heap_offset) / sectors_per_cluster;
    for _ in 0..16 {
        let needed = ((cluster_count + 2) * 4).div_ceil(SECTOR).max(1);
        if needed > fat_length {
            fat_length = needed;
        }
        heap_offset = u64::from(FAT_OFFSET) + fat_length;
        if total_sectors <= heap_offset {
            return Err(invalid("image too small for exFAT metadata"));
        }
        let next_count = (total_sectors - heap_offset) / sectors_per_cluster;
        if next_count == cluster_count {
            break;
        }
        cluster_count = next_count;
    }
    if cluster_count == 0 || cluster_count > u64::from(MAX_CLUSTER_COUNT) {
        return Err(invalid("cluster count out of range"));
    }
    let cluster_count = cluster_count as u32;
    let fat_length_u32 = u32::try_from(fat_length).map_err(|_| invalid("FAT too large"))?;
    let heap_offset_u32 =
        u32::try_from(heap_offset).map_err(|_| invalid("heap offset too large"))?;
    let volume_length = heap_offset + u64::from(cluster_count) * sectors_per_cluster;
    if volume_length > total_sectors {
        return Err(invalid("volume exceeds image size"));
    }
    let bitmap_length = u64::from(cluster_count).div_ceil(8);
    let upcase_table_data = upcase_table();
    let upcase = UpCase::from_table(upcase_table_data.clone());
    let (upcase_bytes, upcase_checksum) = upcase_checksum_bytes(&upcase_table_data);
    let upcase_length = upcase_bytes.len() as u64;

    let mut allocator = Allocator {
        next: 2,
        last_cluster: cluster_count + 1,
        bitmap: vec![0u8; bitmap_length as usize],
        fat_entries: Vec::new(),
    };
    // Root directory is always cluster 2.
    let root_first = allocator
        .alloc_contiguous(root.clusters)
        .map_err(BuildError::Invalid)?;
    if root_first != 2 {
        return Err(invalid("root directory must start at cluster 2"));
    }
    for i in 0..root.clusters {
        let cluster = root_first + i;
        let value = if i + 1 == root.clusters {
            EOC
        } else {
            cluster + 1
        };
        allocator.set_fat(cluster, value);
    }
    root.first_cluster = root_first;
    let bitmap_clusters = (bitmap_length.div_ceil(cluster_bytes)) as u32;
    // Neither of these two entries can say "contiguous": they need a chain.
    let bitmap_first = allocator
        .alloc_fat_chain(bitmap_clusters)
        .map_err(BuildError::Invalid)?;
    let upcase_clusters = upcase_length.div_ceil(cluster_bytes) as u32;
    let upcase_first = allocator
        .alloc_fat_chain(upcase_clusters)
        .map_err(BuildError::Invalid)?;
    allocate_tree(&mut root, &mut allocator, cluster_bytes).map_err(BuildError::Invalid)?;

    let mut used = 0u32;
    for bit in 0..cluster_count {
        let byte = allocator.bitmap[bit as usize / 8];
        if byte & (1 << (bit % 8)) != 0 {
            used += 1;
        }
    }
    let free_clusters = cluster_count - used;

    // Boot region (main and backup).
    let mut boot_region = vec![0u8; 12 * SECTOR as usize];
    {
        let boot = &mut boot_region[..SECTOR as usize];
        boot[0..3].copy_from_slice(&[0xeb, 0x76, 0x90]);
        boot[3..11].copy_from_slice(b"EXFAT   ");
        push_u64(boot, 64, 0); // PartitionOffset
        push_u64(boot, 72, volume_length);
        push_u32(boot, 80, FAT_OFFSET);
        push_u32(boot, 84, fat_length_u32);
        push_u32(boot, 88, heap_offset_u32);
        push_u32(boot, 92, cluster_count);
        push_u32(boot, 96, root_first);
        push_u32(boot, 100, 0x424d_4c31); // VolumeSerialNumber
        push_u16(boot, 104, 0x0100); // FileSystemRevision 1.0
        push_u16(boot, 106, 0); // VolumeFlags
        boot[108] = 9; // BytesPerSectorShift (512)
        boot[109] = spc_shift;
        boot[110] = FAT_COUNT;
        boot[111] = 0x80; // DriveSelect
        boot[112] = 0xff; // PercentInUse unknown
        boot[510..512].copy_from_slice(&[0x55, 0xaa]);
    }
    let mut checksum = 0u32;
    for index in 0..11usize {
        for offset in 0..SECTOR as usize {
            if index == 0 && matches!(offset, 106 | 107 | 112) {
                continue;
            }
            checksum = ((checksum & 1) << 31)
                .wrapping_add(checksum >> 1)
                .wrapping_add(u32::from(boot_region[index * 512 + offset]));
        }
    }
    for chunk in boot_region[11 * 512..12 * 512].chunks_exact_mut(4) {
        chunk.copy_from_slice(&checksum.to_le_bytes());
    }
    write(0, &boot_region).map_err(BuildError::Write)?;
    write(12 * SECTOR, &boot_region).map_err(BuildError::Write)?;

    // FAT.
    let fat_bytes_len =
        usize::try_from(fat_length * SECTOR).map_err(|_| invalid("FAT too large"))?;
    if fat_bytes_len > 256 * 1024 * 1024 {
        return Err(invalid("FAT metadata too large"));
    }
    let mut fat = vec![0u8; fat_bytes_len];
    // Reserved entries 0 and 1.
    push_u32(&mut fat, 0, 0xFFFF_FFF8);
    push_u32(&mut fat, 4, EOC);
    for &(cluster, value) in allocator.fat_entries.iter() {
        let at = cluster as usize * 4;
        if at + 4 > fat.len() {
            return Err(invalid("FAT entry out of range"));
        }
        push_u32(&mut fat, at, value);
    }
    write(u64::from(FAT_OFFSET) * SECTOR, &fat).map_err(BuildError::Write)?;

    let data_offset = heap_offset * SECTOR;
    let bitmap_offset = data_offset + u64::from(bitmap_first - 2) * cluster_bytes;
    write(bitmap_offset, &allocator.bitmap).map_err(BuildError::Write)?;
    let upcase_offset = data_offset + u64::from(upcase_first - 2) * cluster_bytes;
    write(upcase_offset, &upcase_bytes).map_err(BuildError::Write)?;

    let write_context = WriteContext {
        upcase: &upcase,
        upcase_checksum,
        bitmap_first,
        bitmap_length,
        upcase_first,
        upcase_length,
        cluster_bytes: cluster_bytes as usize,
        data_offset,
    };
    write_dir(&root, true, &write_context, &mut write)?;

    let mut built_files = Vec::new();
    collect_files(&root, "", cluster_bytes, data_offset, &mut built_files);

    Ok(BuiltImage {
        size_bytes: total_bytes,
        volume_length: volume_length * SECTOR,
        sectors_per_cluster_shift: spc_shift,
        cluster_bytes: cluster_bytes as u32,
        total_clusters: cluster_count,
        free_clusters,
        data_offset,
        fat_offset: FAT_OFFSET,
        fat_length: fat_length_u32,
        cluster_heap_offset: heap_offset_u32,
        bitmap_first_cluster: bitmap_first,
        upcase_first_cluster: upcase_first,
        root_first_cluster: root_first,
        files: built_files,
    })
}
