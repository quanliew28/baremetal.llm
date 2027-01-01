# Programs for the iPad mini 4's GPU

`bmkern.c` builds our GPU programs with Mesa's `nir_builder` and compiles them
for the Apple A8. The results are in
`platform/ipad-mini4/src/gpu/programs/*.usc`. Nothing of Mesa is part of the
kernel. To make them again:

```sh
git clone https://github.com/OrchardLinux/mesa && cd mesa
git checkout f53b4fc9ccf1c7612dab2c8ba891bd64c1566d15
git apply ../mesa.patch                      # leaves out what is not needed
cp ../bmkern.c src/imagination/g9p/
meson setup build -Dplatforms=macos -Dvulkan-drivers= -Dgallium-drivers= \
  -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dllvm=disabled \
  -Dbuild-tests=false -Dzstd=disabled -Dtools=imagination
ninja -C build src/imagination/g9p/bmkern
build/src/imagination/g9p/bmkern OUTPUT_DIRECTORY
```

It prints how many registers each program uses and the order of its buffers;
both are written down in `platform/ipad-mini4/src/gpu/mul.rs` and `check.rs`.
