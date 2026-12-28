# What is in the photos

Made by `fabric photos`. The numbers are in photos.json.

|  | train | validation | test |
|---|---:|---:|---:|
| Photos | 726 | 220 | 142 |
| Faults | 955 | 271 | 162 |

Only 147 faults have an outline that somebody drew. The other 1241 are marked with a rectangle, which also contains plain cloth. 2 photos have no fault at all.

## Which fault comes from which factory

| Photos with this fault | F1 | F2 | F3 | F4 |
|---|---:|---:|---:|---:|
| Dropped stitch |  |  |  | 116 |
| Hole |  | 1 | 3 | 117 |
| Line across the cloth |  |  |  | 93 |
| Knot | 113 |  |  |  |
| Oil spot |  | 86 |  |  |
| Setup fault |  |  | 108 |  |
| Slub |  |  |  | 118 |
| Line along the cloth |  |  |  | 179 |
| Yarn dust | 16 | 176 | 1 |  |

Most kinds come from one factory only. This is the trap: whoever recognises the factory almost knows the fault.

## How often the fault can be guessed without looking

| Clue | Right (validation photos) |
|---|---:|
| always the most common kind | 19% |
| from the factory | 50% |
| from the factory and the photo's size | 66% |

## How large the faults are

| Fault | Faults | Typical size | Small ones (1 in 10 is smaller) |
|---|---:|---:|---:|
| Dropped stitch | 127 | 6.39% | 1.27% |
| Hole | 122 | 0.51% | 0.22% |
| Line across the cloth | 95 | 9.13% | 5.53% |
| Knot | 114 | 1.00% | 0.38% |
| Oil spot | 154 | 0.51% | 0.01% |
| Setup fault | 130 | 5.66% | 0.50% |
| Slub | 118 | 3.07% | 0.98% |
| Line along the cloth | 299 | 6.37% | 2.39% |
| Yarn dust | 229 | 0.44% | 0.15% |

Sizes are shares of the photo's area.

## The same cloth on both sides of the split

The authors kept near-identical photos on one side of the split. Our own check compares the fine structure of the cloth and finds more: the same scene in other colours, and the same piece of cloth with another fault on it. 148 such pairs cross the split. A model could score on them by remembering the cloth.

![Left: training photos. Right: their twins in the validation photos.](same_cloth.jpg)

Left: training photos. Right: their twins in the validation photos. (Photos: BDFD9, CC BY 4.0, made smaller.)

So 52 training photos and 18 validation photos are left out of everything that follows. The test photos stay as published. That leaves 674 photos for training, 202 for validation and 142 for the test.

How the limit was chosen: of 370,895 pairs of photos from two different factories, which can't show the same cloth, only 2 are above it. Both contain a photo that is in the set twice, under two factories.
