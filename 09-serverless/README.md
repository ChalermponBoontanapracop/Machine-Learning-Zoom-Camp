## serverless

This lesson covers how to turn a trained deep learning model into a serverless prediction service. The process connects model inference, image preprocessing, request handling, container packaging, and cloud deployment.

### Model Inference with ONNX

**ONNX (Open Neural Network Exchange)** provides a format for storing trained models that can be executed using ONNX Runtime. Before inference, we inspect the model's input and output names, tensor shapes, and data types to understand the interface it expects.

The hair classifier receives an image tensor and returns the probability of straight hair. SHA-256 checksums verify that the model files and sample image match the reference assets, helping make the experiment reproducible.

### Consistent Image Preprocessing

Images must be prepared in the same way as the model's reference setup. This includes converting to RGB, resizing with the specified interpolation method, converting pixel values to floating-point numbers, and applying channel normalization.

The image dimensions must also be arranged correctly. This model expects `(batch, channels, height, width)`, so preprocessing changes the channel order and adds a batch dimension. Keeping these steps consistent helps reproduce predictions across environments.

### Lambda Handler and JSON Responses

A **Lambda handler** is the function that receives an event and coordinates the prediction process. It reads the image URL, downloads and preprocesses the image, runs inference, and formats the result.

The handler supports both direct events and API Gateway-style events. It returns a status code and a JSON response body containing the predicted probability and a Boolean classification based on a threshold.

### Packaging and Local Testing with Docker

**Docker** packages the model, handler, and dependencies into a container image. The Dockerfile defines the base runtime, installs pinned library versions, copies the required files, and specifies the handler.

An AWS Lambda base image includes components for local testing. Running the container allows us to invoke the function through a local HTTP endpoint and compare its predictions with the notebook results before deployment.

### Deploying with ECR and AWS Lambda

**Amazon Elastic Container Registry (ECR)** stores the container image. **AWS Lambda** uses that image to run the prediction function when a request arrives.

Deployment requires compatible image architecture, appropriate permissions, and an ECR repository in the same Region as the Lambda function. Referencing the image by its digest identifies the exact version being deployed.

The workflow separates the responsibilities of each component. The model calculates predictions, the handler manages requests and responses, Docker packages the application, and AWS provides the infrastructure to run it.
