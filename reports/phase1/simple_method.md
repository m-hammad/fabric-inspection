# The simple method

Made by `fabric simple-method`. The numbers are in simple_method.json.

It marks every place that looks unlike the rest of the cloth. On 202 validation photos it finds 62% of the faults (margin of error: 56% to 70%). 41% of its marks lie on a fault, and it raises 1.0 false alarms per photo. It can't name a fault.

| Fault | Faults | Found |
|---|---:|---:|
| Dropped stitch | 25 | 88% |
| Hole | 23 | 61% |
| Line across the cloth | 23 | 9% |
| Knot | 20 | 50% |
| Oil spot | 30 | 63% |
| Setup fault | 24 | 75% |
| Slub | 19 | 74% |
| Line along the cloth | 27 | 67% |
| Yarn dust | 41 | 68% |

Limits, chosen on the same photos: marked from 0.4, at least 0.320% of the photo.
