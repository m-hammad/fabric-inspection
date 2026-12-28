# When the app refuses a photo

Made by `fabric photo-quality`. The numbers are in photo_quality.json.

Measured on 200 training photos, as they are and spoiled on purpose. Brightness and sharpness: lowest / middle / highest.

| Photos | Brightness | Sharpness | Refused |
|---|---:|---:|---:|
| as they are | 63.6 / 162.4 / 213.0 | 5.8 / 30.0 / 116.1 | 0% |
| out of focus | 63.7 / 162.4 / 213.3 | 0.5 / 0.8 / 3.3 | 100% |
| a tenth of the light | 5.9 / 15.7 / 20.7 | 9.3 / 32.2 / 123.3 | 100% |

The app refuses a photo darker than 35, brighter than 245 or less sharp than 4.
