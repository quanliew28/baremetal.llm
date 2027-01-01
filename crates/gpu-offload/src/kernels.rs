//! The embedded `dp2acc` kernel packages. Nothing else is ever dispatched.

use split_load::layout::LAYOUTS;

macro_rules! package {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!(
                "../../../tools/adreno-compiler/artifacts/",
                $name,
                ".akp"
            )) as &[u8],
        )
    };
}

/// One weight type's layout and its two kernels.
#[derive(Debug)]
pub struct Format {
    pub ty: compute::GgmlType,
    /// Weights per block.
    pub block: usize,
    /// Weight data words per block.
    pub data_words: usize,
    /// Tokens one `gemm` invocation computes.
    pub per: usize,
    /// Rows one invocation computes, from a layout with that many rows
    /// interleaved (`adreno_repack::interleave_rows`). Rows start at multiples.
    pub r: usize,
    pub gemv: (&'static str, &'static [u8]),
    pub gemm: (&'static str, &'static [u8]),
    /// `gemv` and `gemm` that read the weights through a texel buffer: the
    /// same layout and words ([`crate::Loads`]).
    pub texel: Option<Texel>,
    /// Optional Q4_0 single-token texel kernel, with the standard batch kernel.
    pub q4_texel: Option<(&'static str, &'static [u8])>,
}

#[derive(Debug)]
pub struct Texel {
    pub gemv: (&'static str, &'static [u8]),
    pub gemm: (&'static str, &'static [u8]),
    /// Tokens one invocation of this `gemm` computes.
    pub per: usize,
}

pub static FORMATS: [Format; 6] = [
    Format {
        ty: LAYOUTS[0].ty,
        block: LAYOUTS[0].block,
        data_words: LAYOUTS[0].data_words,
        per: 4,
        r: LAYOUTS[0].r,
        gemv: package!("gemv_q4_0_dp2"),
        gemm: package!("gemm_q4_0_dp2"),
        q4_texel: Some(package!("gemv_q4r1_tex_dp2")),
        texel: None,
    },
    Format {
        ty: LAYOUTS[1].ty,
        block: LAYOUTS[1].block,
        data_words: LAYOUTS[1].data_words,
        per: 4,
        r: LAYOUTS[1].r,
        gemv: package!("gemv_q8_0_dp2"),
        gemm: package!("gemm_q8_0_dp2"),
        q4_texel: None,
        texel: None,
    },
    Format {
        ty: LAYOUTS[2].ty,
        block: LAYOUTS[2].block,
        data_words: LAYOUTS[2].data_words,
        per: 2,
        r: LAYOUTS[2].r,
        gemv: package!("gemv_tq1_0_dp2"),
        gemm: package!("gemm_tq1_0_dp2"),
        q4_texel: None,
        texel: None,
    },
    // `TQ1_0` again, 2 bits a weight and four rows interleaved: both kernels
    // read the one layout.
    Format {
        ty: LAYOUTS[3].ty,
        block: LAYOUTS[3].block,
        data_words: LAYOUTS[3].data_words,
        per: 2,
        r: LAYOUTS[3].r,
        gemv: package!("gemv_t2r4s_dp2"),
        gemm: package!("gemm_t2r4_dp2"),
        // Four rows by four tokens, activations through shared memory,
        // 128-wide groups: session 10's best batch kernel.
        // One token: a workgroup reads runs of 16 consecutive blocks, 94 to
        // 99 G weight-tokens/s against 55 to 64 for a stream per row group.
        q4_texel: None,
        texel: Some(Texel {
            gemv: package!("gemv_t2r4g_tex_dp2"),
            gemm: package!("gemm_t2r4t4sw_tex_dp2"),
            per: 4,
        }),
    },
    // `Q4_0`, four rows interleaved: twice the one-row rate on a matrix of
    // TinyLlama's size, half of it on one of SmolLM2's
    // ([`Q4R4_MIN_WEIGHTS`]).
    Format {
        ty: LAYOUTS[4].ty,
        block: LAYOUTS[4].block,
        data_words: LAYOUTS[4].data_words,
        per: 2,
        r: LAYOUTS[4].r,
        gemv: package!("gemv_q4r4s_dp2"),
        gemm: package!("gemm_q4r4_dp2"),
        q4_texel: Some(package!("gemv_q4r4s_tex_dp2")),
        texel: None,
    },
    // `Q3_K`, the output head: weights always through a texel buffer.
    Format {
        ty: LAYOUTS[5].ty,
        block: LAYOUTS[5].block,
        data_words: LAYOUTS[5].data_words,
        per: 1,
        r: LAYOUTS[5].r,
        gemv: package!("gemv_q3kr4_tex_dp2"),
        gemm: package!("gemm_q3kr4_tex_dp2"),
        q4_texel: None,
        texel: None,
    },
];
