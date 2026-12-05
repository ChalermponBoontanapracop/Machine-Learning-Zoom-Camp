# Homework 9 — Serverless Deep Learning

This homework explores how to turn a pretrained image classifier into a prediction service. The model classifies hair as straight or curly and returns the probability of straight hair.

I first tested image preprocessing and model inference in Google Colab. I then packaged the model and prediction code into an AWS Lambda-compatible Docker container and tested it locally on Windows.

## Project Files

| File | Purpose |
| --- | --- |
| `serverless_deep_learning_homework.ipynb` | Colab notebook containing asset verification, preprocessing, inference, and handler tests |
| `Dockerfile` | Defines the Lambda-compatible container image |
| `lambda_function.py` | Implements image processing, inference, and the Lambda handler |
| `smoke_test.py` | Checks that the prediction function returns a valid result |
| `requirements.txt` | Pinned dependencies for running the Python code directly |
| `requirements-lambda.txt` | Pinned dependencies installed in the container |
| `asset_manifest.json` | Reference checksums and the model interface |

The external model weights are downloaded separately before running the project.

## 1. Downloading and Verifying the Assets

The reference model consists of two files. `hair_classifier_v1.onnx` contains the model graph, and `hair_classifier_v1.onnx.data` contains its external weights. Both files must remain together with their original filenames.

Run these commands in PowerShell from the homework directory to download the model and sample image.

```powershell
$prefix = "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"

curl.exe -fL -o hair_classifier_v1.onnx "$prefix/hair_classifier_v1.onnx"
curl.exe -fL -o hair_classifier_v1.onnx.data "$prefix/hair_classifier_v1.onnx.data"
curl.exe -fL -o sample.jpeg "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
```

I calculated the SHA-256 checksums and compared them with `asset_manifest.json`.

```powershell
Get-FileHash hair_classifier_v1.onnx, hair_classifier_v1.onnx.data, sample.jpeg -Algorithm SHA256 |
    Format-List

Get-Content asset_manifest.json
```

All three checksums matched. This confirmed that the experiments used the reference model and image specified by the homework.

## 2. Inspecting the Model

I loaded the model with ONNX Runtime and selected `CPUExecutionProvider`, as required by the assignment.

The input node is named `input` and has shape `(batch, 3, 200, 200)`. The dimensions represent the batch size, color channels, image height, and image width.

The output node is named `output` and has shape `(batch, 1)`. Each image produces one value representing the probability of straight hair.

## 3. Preparing the Image

The preprocessing follows the reference setup exactly. It converts the image to RGB, resizes it to 200 × 200 using bilinear interpolation, and converts the pixel values to `float32`.

The pixel values are divided by 255 and normalized using the specified channel means and standard deviations.

```python
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
```

Finally, preprocessing changes the channel order and adds a batch dimension, producing a tensor with shape `(1, 3, 200, 200)`.

The first normalized value of the red channel, `tensor[0, 0, 0, 0]`, was **-1.056**. A negative value is possible because normalization subtracts the channel mean before dividing by its standard deviation.

## 4. Running ONNX Inference

The reference image produced a straight-hair probability of **0.727697**, approximately 72.77%. Rounded to three decimal places, the result is **0.728**.

The notebook contains the code and saved outputs for these experiments.

## 5. Testing the Lambda Handler

The supplied handler receives an image URL, downloads the image, applies preprocessing, and runs the model.

It accepts either a direct event containing `image_url` or an API Gateway-style event containing the request as a JSON string in `body`.

The prediction contains two fields.

- `straight_probability` gives the probability of straight hair.
- `straight` gives a Boolean decision using a threshold of `0.5`.

The Python smoke test returned the following result.

```python
{'straight_probability': 0.727697, 'straight': True}
```

The handler wraps this prediction in a response containing `statusCode`, `headers`, and `body`.

To run the smoke test locally, install the dependencies in a separate environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
```

## 6. Building and Running the Container

The Dockerfile uses the AWS Lambda Python 3.13 base image, pinned to a specific digest. It installs the dependencies from `requirements-lambda.txt` and copies the handler and both model files into the image.

I built the image from the homework directory.

```powershell
docker build -t mlzoomcamp-2026-serverless .
```

I then started the container.

```powershell
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
```

The port mapping makes the container's invocation endpoint accessible through port 9000 on the local machine. This terminal stays open while the container waits for requests.

## 7. Invoking the Local Lambda Container

From another PowerShell terminal, I sent the reference image URL to the local invocation endpoint.

```powershell
$payload = @{
    image_url = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
} | ConvertTo-Json

$response = Invoke-RestMethod `
    -Method Post `
    -Uri "http://localhost:9000/2015-03-31/functions/function/invocations" `
    -ContentType "application/json" `
    -Body $payload

$response | ConvertTo-Json
```

The container returned the following response.

```json
{
  "statusCode": 200,
  "headers": {
    "Content-Type": "application/json"
  },
  "body": "{\"straight_probability\": 0.727697, \"straight\": true}"
}
```

I parsed the JSON string in `body` to read the probability.

```powershell
$result = $response.body | ConvertFrom-Json
"{0:F3}" -f $result.straight_probability
```

The result was **0.728**, matching the notebook inference result. This confirmed consistent predictions across the two tested environments.

The container can be stopped by pressing `Ctrl+C` in the terminal running `docker run`.

## Homework Answers

| Question | Answer |
| --- | --- |
| 1. Output node name | `output` |
| 2. Target image size | `200x200` |
| 3. First normalized R-channel value | `-1.056` |
| 4. ONNX output probability | `0.728` |
| 5. Lambda runtime base image | `public.ecr.aws/lambda/python:3.13` |
| 6. Container output probability | `0.728` |

## AWS Deployment Progress

After completing the local tests, I started preparing deployment to AWS.

I created a private Amazon ECR repository named `mlzoomcamp-2026-serverless` in the `ap-southeast-2` Region. The repository uses immutable image tags and AES-256 encryption.

I also attempted to use AWS CloudShell to build and upload the image through the browser. CloudShell could not create its environment because the new AWS account was still undergoing verification. The console indicated that verification could take up to two days.

Cloud deployment is pending account verification. Uploading the image to ECR and creating the Lambda function remain the next steps.

## What I Learned

This homework connected notebook inference with a callable prediction service. Verifying the assets and following the reference preprocessing helped reproduce the same prediction in Colab and the local container.

I learned how the components work together. ONNX Runtime runs the model, the handler processes requests and formats responses, and Docker packages the code and its dependencies.

The AWS preparation also introduced the role of a container registry. ECR stores the image that a Lambda function can use when the cloud deployment is completed.

## Reference

The reference assets, handler, smoke test, Dockerfile, and dependency files are provided by DataTalksClub. The notebook and reported results document my work on the assignment.

[Machine Learning Zoomcamp 2026 — Homework 9](https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/main/cohorts/2026/homework/09-serverless/homework.md)
