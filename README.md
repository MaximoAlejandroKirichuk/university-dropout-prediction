# University Dropout Prediction

We built this academic group project to see how many students at risk of dropping out could be flagged after one semester, when tutors would still have more time to offer support. We compared two logistic regression models on the same held-out test set: one used data available after the first semester, and the other also used second-semester results.

**Key finding:** The first-semester model flagged 242 of the 284 students who dropped out in the test set. The two-semester model flagged 256, catching 14 more cases with an additional semester of data. The data came from one institution, and the study did not test whether tutoring prevents dropout.

**My contribution:** I contributed to the Colab notebook, helped clean the data, and worked with the team to understand the problem.

## Explore the project

- **[Study notebook](TP_Desercion_Grupo2.ipynb):** The main project. It documents the data preparation, model training, and evaluation.
- **[Interactive demo](local-demo/README.md):** An optional way to try the comparison with two fictional profiles. It shows what data the second semester adds and whether the model's conclusion changes. The demo displays precomputed estimates and is not intended to assess real students.

## Try the demo locally

With Node.js 22, run:

```sh
cd local-demo
npm ci
npm run dev
```

Open [http://127.0.0.1:4324](http://127.0.0.1:4324). No Python server is needed.
