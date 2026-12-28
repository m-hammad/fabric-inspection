# Small photos for the quick check

`uv run fabric check-model` lets both finished models look at these photos and fails when one of them
got clearly worse. CI does that on every change. They are also handy for trying out the app.

- `photos/`: two validation photos of every kind of fault, made smaller. They were picked at random by
  `fabric pick-check-photos`, not because a model does well on them.
- `labels.json`: the faults on them, as labelled by the photo set's authors.
- `expected.json`: what the models found when the results were last accepted with
  `fabric check-model --accept`.

A handful of photos can't tell how good a model is. For that, see `reports/phase3/final_test.md`. The
finder raises more false alarms here than usual, most of them on a single photo, because these copies
are compressed more than photos from a phone. On all validation photos together, such compression made
little difference.

**Where the photos come from:** BDFD9, version 3, by Prious Chandra Nath, Farhin Zahra, Aminul Islam,
MD. Meraz Ahasan Shah, M. Saef Ullah Miah and M. Mostafizur Rahman, Mendeley Data,
[doi:10.17632/z49cc7zvfc.3](https://doi.org/10.17632/z49cc7zvfc.3), published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
