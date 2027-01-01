# Frequently asked questions

### Can I try this without a phone?

Yes. Follow the [host and QEMU quick start](QUICKSTART.md). The hosted CLI runs a model directly. QEMU exercises a freestanding ARM64 kernel. Neither measures phone speed.

### Does bare metal replace Android?

The supported POCO F3 procedure loads an image into RAM. Android remains on storage. Read [recovery](RECOVERY.md) before attempting a boot. Do not flash a partition or use an Alioth image on another device.

### Can I run this on Joyeuse?

You can test its validator on a computer. Boot and inference remain unverified on that handset. See [hardware support](PORTING.md).

### Why is GPU generation slower?

Submission and transfer costs can dominate small operations. Check the [benchmark protocol](PERFORMANCE.md) and compare the exact model and quantization you intend to use. There is no production Hexagon NPU path.

### Can two phones pool RAM?

The [request pool](phase41/README.md) needs complete copies of the model. The [layer pipeline](DISTRIBUTED.md) splits a dense Llama model into two partitions with some duplicated tensors. A Mac and one POCO F3 passed parity over USB and Wi-Fi, including local takeover after a worker disconnect. Two physical phones remain untested.

### Are generated apps reliable enough to install without review?

Review the code and verify the requested behavior first. The original-program development trial passed 131 of 200 cases. Some generated checks accepted the wrong behavior. See [trial limits](phase39/README.md).

### Is there a stable release?

The checkout identifies itself as `0.1.0-alpha.2`. A merged source change does not establish that a signed APK or release archive has been published. See the [release guide](RELEASE.md).
