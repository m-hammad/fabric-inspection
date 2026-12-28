# The phone model

Made by `fabric compare-phones`. The numbers are in phone.json. All scores are on the 202 validation photos; the times are from one laptop with 2 threads, not from a phone.

| Model | MB | ms per photo | Faults found | Marks right | Balance | Names right |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch finder | 2.58 | 95 | 90% | 88% | 0.89 (0.85 to 0.92) | 95% |
| phone-helped, 384 px | 0.29 | 11 | 82% | 90% | 0.86 (0.81 to 0.90) | 88% |
| phone-helped, 512 px | 0.29 | 19 | 84% | 87% | 0.86 (0.80 to 0.90) | 90% |
| phone-helped, 640 px | 0.29 | 28 | 86% | 88% | 0.87 (0.82 to 0.91) | 92% |
| phone-alone, 384 px | 0.29 | 11 | 84% | 86% | 0.85 (0.80 to 0.89) | 88% |
| phone-alone, 512 px | 0.29 | 19 | 85% | 84% | 0.84 (0.79 to 0.89) | 88% |
| phone-alone, 640 px | 0.29 | 28 | 86% | 77% | 0.81 (0.76 to 0.85) | 90% |
| phone-helped, 384 px, before shrinking | 0.55 | 10 | 83% | 89% | 0.86 (0.81 to 0.90) | 89% |

`helped`: also learned from the PyTorch finder's answers. `alone`: only from the labels. The number is the side of the square that the photo is squeezed into.

The phone page uses **phone-helped, 384 px**: the fastest version whose balance is at most 0.02 below the best one.
