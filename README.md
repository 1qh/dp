# dp

Find and repair laser-damaged photosites from the sensor's own statistics.

A damaged photosite sits at one fixed address for every frame the sensor ever takes, and it departs
from its neighbours the same way every time. Scene content cannot do that. `dp` accumulates the
sign of that departure across many raw frames, confirms each candidate against rendered images so
an invisible response variation is not mistaken for damage, and repairs the mosaic where a defect
is still one number rather than the hundred pixels it becomes after demosaicing.

## Use

```sh
dp build   ~/raws accumulated.npz          # sign evidence across every frame
dp confirm accumulated.npz ~/renders map.npz
dp emit    map.npz ~/raws/one.ARW out/     # mask, .badpixels sidecar, DNG opcode
dp fix     map.npz ~/converted             # patch the mosaic in place
```

## Artifacts

| File                       | For                                                                                    |
| -------------------------- | -------------------------------------------------------------------------------------- |
| `mask.pgm`                 | the machine — one lit pixel per damaged site, at the frame's dimensions                |
| `<make> <model>.badpixels` | RawTherapee and darktable, applied to every raw from that body                         |
| `OpcodeList1.bin`          | a DNG `FixBadPixelsList` opcode; the reader interpolates, stored pixels stay untouched |
