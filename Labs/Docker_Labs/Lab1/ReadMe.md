docker build -t lab1:v1 .

docker save lab1:v1 > my_image.tar

docker run lab1:v1

## Modifications

I changed the dataset, the model, and the output of this lab.

| | Original | Modified |
|---|---|---|
| Dataset | Iris | Breast Cancer (from scikit-learn) |
| Model | Random Forest | Gradient Boosting |
| Output | One success message | Accuracy, classification report, saved model and `metrics.json` |
| Image version | `lab1:v1` | `lab1:v2` |

### Build and run

```
docker build -t lab1:v2 .
docker run --rm -e OUTPUT_DIR=/app/output -v "$(pwd)/output:/app/output" lab1:v2
```

The `-v` option saves the model and metrics to an `output/` folder on your computer. Without it, the files disappear when the container exits.

### Result

Test accuracy: **0.956**
