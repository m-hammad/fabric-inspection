# Can a model cheat?

Made by `fabric cheat-test`. The numbers are in cheating.json.

Tested on 197 validation photos with one kind of fault. Nine kinds are possible.

| What the model sees | Fault named right | Margin of error | Photos |
|---|---:|---:|---:|
| whole photo | 98% | 96% to 99% | 197 |
| the same photos, fault covered | 69% | 62% to 76% | 189 |
| only plain cloth, never a fault | 82% | 77% to 87% | 197 |
| no picture at all: always the most common kind | 19% | - | 197 |
| no picture at all: from the factory | 50% | - | 197 |
| no picture at all: from the factory and the photo's size | 66% | - | 197 |
