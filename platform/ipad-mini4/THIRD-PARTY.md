# Notices for the iPad mini 4 code

These parts of `src/` follow code that others published under the MIT licence
(some of it as "GPL-2.0-only OR MIT", of which we use MIT):

- `gpu/image.rs`, `gpu/firmware.rs`, `gpu/bus.rs`, `gpu/memory.rs`, and the
  job record in `gpu/job.rs`: the Apple backend of the `powervr` kernel driver
  of [Orchard Linux](https://github.com/OrchardLinux/orchard), commit
  `7b527b8db221f238fae664dcce64e4a90bcd295f`, `pvr_apple_s8003.c`,
  Copyright © Henrik Klee, Berkay Kösebay and the other authors
- the control stream in `gpu/job.rs`: that project's fork of
  [Mesa](https://github.com/OrchardLinux/mesa), commit
  `f53b4fc9ccf1c7612dab2c8ba891bd64c1566d15`, `src/imagination/g5p/g5p_cdm.h`,
  `src/imagination/g9p/g9p_cdm.h` and `src/imagination/vulkan/`, same authors
- `usb/`, `clock.rs` and `touch/bus.rs`: register names and orders of
  [m1n1](https://github.com/AsahiLinux/m1n1), Copyright © The Asahi Linux
  Contributors

`src/gpu/programs/*.usc` are our own programs (`tools/ipad-gpu/bmkern.c`),
compiled with the Mesa fork above.

Other facts about the hardware come from the notes of the Orchard Linux project
and from Linux's device trees, read as documentation. No code of theirs under
the GPL is here. Apple's firmware for the touch screen and the GPU is not here
either: the owner of an iPad takes it from the iPad's own restore image.

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
