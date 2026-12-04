# Third-party notices

## YuhanWang03/Yelp-Project (MIT License)

Portions of `src/yelp_regression/baseline.py` and `src/yelp_regression/train.py` are adapted
from ideas and structure in <https://github.com/YuhanWang03/Yelp-Project>
(commit `6e45080ca8b00adfbef8bccdea42f43740cced76`). No file was copied verbatim. The original
license notice:

```
MIT License

Copyright (c) 2026 YuhanWang03

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## huspark/fine-grained-sentiment-analysis-with-bert (no license found)

No code from this repository is included. It was consulted only for the publicly described idea
of comparing MSE with Smooth L1 for rating regression; `src/yelp_regression/losses.py` is an
independent implementation.

## Data and models

- Yelp Open Dataset (Kaggle `yelp-dataset/yelp-dataset`): subject to the Yelp Dataset Terms of
  Use. The data is **not** included in this project and must not be redistributed.
- `google-bert/bert-base-uncased` (Apache-2.0), `FacebookAI/roberta-base` (MIT),
  `distilbert/distilbert-base-uncased` (Apache-2.0) are downloaded at runtime from the Hugging
  Face Hub; fine-tuned checkpoints are derived works under those licenses.

## Python libraries

PyTorch, Hugging Face Transformers / Datasets / Accelerate, scikit-learn, pandas, NumPy, SciPy,
PyArrow, matplotlib, PyYAML, joblib, safetensors and (optional) Gradio are used as installed
dependencies under their own licenses; none of their source is vendored here.
