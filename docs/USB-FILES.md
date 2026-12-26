# USB files on alioth (experimental)

Both modes lose data at reboot. They use independent RAM stores. Neither exports UFS or feeds model loading. Keep the existing RAM boot, watchdog, deadline, thermal and recovery settings. No physical test is recorded yet.

## Network mode

Use the working ACM + ECM configuration (bmllm.usb=acm bmllm.net=usb). On the connected computer open http://192.168.77.1/ and enter the displayed code. Choose Files to list, upload, replace, download or delete. The same collection is at http://192.168.77.1/dav/ with Basic user usb and the displayed code as password. Only use a trusted direct cable. HTTP is unencrypted.

Example host check with curl (each command prompts for the code)

    curl -u usb -T example.txt http://192.168.77.1/dav/example.txt
    curl -u usb -X PROPFIND -H 'Depth: 1' http://192.168.77.1/dav/
    curl -u usb http://192.168.77.1/dav/example.txt -o received.txt
    cmp example.txt received.txt
    curl -u usb -X DELETE http://192.168.77.1/dav/example.txt

Flat collection, 32 files, 64 KiB each. Use 1–96 ASCII letters, digits, dots, underscores or hyphens, excluding . and .. . PUT replaces the named file. Use Content-Length. Basic DAV subset with fixed properties, no locking, nested directories, MOVE, conditional updates or chunked encoding. Finder compatibility unverified. Do not rely on this as a synchronized drive.

## Mass storage mode

Use bmllm.usb=acm bmllm.msc=ram and omit bmllm.net=usb (network wins if both are set). A connected host has full read/write access without a code. The intended disk is a 1 MiB FAT12 volume labeled BMLLM. The static backing adds 1 MiB of BSS even on other boots. Verify the board memory layout and image size before booting.

Check for serial and interface 2 class 08/06/50. Verify the volume size before copying a disposable test file. Eject, reconnect without rebooting, then read back and compare. Test reset during a transfer and confirm serial still responds. Reboot and confirm the disk starts empty. Never format a disk presented unexpectedly. This is a limited SCSI command set with 512-byte transfers. Malformed requests can require a transport reset. No device throughput, OS mount or recovery claims yet.
