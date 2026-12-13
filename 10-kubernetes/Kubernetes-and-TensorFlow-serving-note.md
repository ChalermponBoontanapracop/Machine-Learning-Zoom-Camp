# Kubernetes and TensorFlow Serving

## Machine Learning Zoomcamp 2026 — Module 10

### Overview

Module 10 focuses on deploying machine learning models using TensorFlow Serving, Docker, and Kubernetes.

The module introduces how to build a scalable model-serving architecture, manage containerized applications, and deploy machine learning services locally and in the cloud.

The main objective is to understand how machine learning models can be deployed, accessed, managed, and scaled in a production-oriented environment.

---

## 1. Introduction to Model Serving

Machine learning models need to be accessible to applications and users after training.

This module introduces a two-tier architecture consisting of:

- **Gateway Service:** Handles incoming requests, data preprocessing, and response formatting.
- **Model Serving Service:** Loads the trained model and performs predictions.

Separating these services allows preprocessing and model inference to be managed and scaled independently.

## 2. TensorFlow Serving

TensorFlow Serving is a system designed to serve trained TensorFlow models efficiently.

Key concepts:

- Converting trained models into TensorFlow SavedModel format.
- Loading and serving models using TensorFlow Serving.
- Communicating with model-serving services through gRPC.
- Sending prediction requests and processing model outputs.

TensorFlow Serving provides an optimized environment for model inference.

## 3. Creating a Preprocessing Service

A preprocessing service prepares incoming data before sending it to the machine learning model.

Its main responsibilities include:

- Receiving prediction requests.
- Downloading or reading input data.
- Transforming data into the required model input format.
- Sending processed data to the model-serving service.
- Returning prediction results to clients.

In this module, Flask is used to create the Gateway API.

## 4. Running Services with Docker Compose

Docker Compose allows multiple containerized services to run together.

The module demonstrates how to connect:

- A Flask Gateway container.
- A TensorFlow Serving container.

Docker Compose simplifies local development by managing service configuration, networking, and communication between containers.

## 5. Introduction to Kubernetes

Kubernetes is a container orchestration platform used to deploy, manage, and scale containerized applications.

The module introduces several important Kubernetes components.

| Component | Description |
|---|---|
| Cluster | A group of machines running Kubernetes |
| Node | A machine that runs application workloads |
| Pod | The smallest deployable computing unit in Kubernetes |
| Deployment | Manages Pods and application replicas |
| Service | Provides network access to Pods |
| ClusterIP | Exposes a service internally within the cluster |
| LoadBalancer | Exposes a service through an external load balancer |
| Ingress | Manages external HTTP and HTTPS access |
| HPA | Automatically adjusts the number of Pods based on metrics |

Understanding these components is essential for deploying machine learning applications with Kubernetes.

## 6. Deploying a Simple Service to Kubernetes

This lesson introduces the process of deploying a containerized application to a local Kubernetes cluster.

The main activities include:

- Creating a local Kubernetes cluster using kind.
- Loading Docker images into the cluster.
- Creating Kubernetes Deployments.
- Managing application Pods.
- Creating Kubernetes Services.
- Testing applications through port forwarding.

This provides the foundation for deploying more complex machine learning services.

## 7. Deploying TensorFlow Models to Kubernetes

This lesson demonstrates how to deploy a machine learning application using two separate Kubernetes services.

The architecture consists of:

**Gateway Service → TensorFlow Serving Service → Machine Learning Model**

The Gateway handles incoming requests and preprocessing, while TensorFlow Serving performs model inference.

Kubernetes manages the Pods and enables communication between the services.

This architecture allows the Gateway and model-serving components to scale independently.

## 8. Deploying Kubernetes Applications to AWS EKS

Amazon Elastic Kubernetes Service (EKS) is a managed Kubernetes service provided by AWS.

The module introduces:

- Creating a Kubernetes cluster on AWS.
- Storing Docker images in Amazon Elastic Container Registry (ECR).
- Deploying containerized applications to EKS.
- Exposing applications through a cloud LoadBalancer.
- Managing cloud resources and deployment configurations.

This lesson demonstrates how a local Kubernetes deployment can be adapted to a cloud environment.

## 9. Module Summary

The module connects several important concepts in machine learning deployment:

- Model serving with TensorFlow Serving.
- API development with Flask.
- Containerization with Docker.
- Multi-container applications with Docker Compose.
- Container orchestration with Kubernetes.
- Local Kubernetes development using kind.
- Cloud deployment using AWS EKS.
- Application scaling with Kubernetes.

The main takeaway is that Kubernetes provides a framework for managing containerized machine learning applications across different environments.

## 10. Exploring Kubernetes Further

The final lesson introduces additional Kubernetes tools and deployment options.

### Local Kubernetes Tools

- kind
- minikube
- k3d
- k3s
- microk8s
- Rancher Desktop
- Docker Desktop Kubernetes

### Managed Kubernetes Services

- Amazon EKS
- Google Kubernetes Engine (GKE)
- Azure Kubernetes Service (AKS)
- DigitalOcean Kubernetes

The lesson also introduces Kubernetes namespaces, which help organize resources within a cluster.

---

# Homework 10 — Kubernetes and Model Serving

## Objective

The homework focuses on deploying a lead-scoring machine learning API from Homework 5 to a local Kubernetes cluster using kind.

Unlike the two-tier TensorFlow Serving architecture introduced in the lessons, this homework deploys a single containerized prediction API.

The objective is to practice Kubernetes deployment, networking, and autoscaling configuration.

## Practical Implementation

The homework covers the following activities:

1. Building a Docker image for the lead-scoring API.
2. Running and testing the API locally.
3. Installing and configuring kubectl and kind.
4. Creating a local Kubernetes cluster.
5. Loading the Docker image into the cluster.
6. Deploying the API using a Kubernetes Deployment.
7. Exposing the API through a ClusterIP Service.
8. Testing predictions using port forwarding.
9. Configuring a Horizontal Pod Autoscaler.
10. Cleaning up Kubernetes resources after completing the exercise.

## Tools Used

| Tool | Purpose |
|---|---|
| Python | Running the prediction client |
| Docker | Building and running the model API |
| kind | Creating a local Kubernetes cluster |
| kubectl | Managing Kubernetes resources |
| Kubernetes Deployment | Managing the application Pod |
| Kubernetes Service | Exposing the API internally |
| HPA | Configuring automatic Pod scaling |

## Homework Results

The lead-scoring API was successfully deployed and tested using Kubernetes.

| Component | Result |
|---|---|
| Docker Image | Successfully built |
| Local Docker API | Successfully tested |
| Kubernetes Cluster | Successfully created |
| Kubernetes Deployment | Successfully deployed |
| Pod Status | Running |
| Kubernetes Service | ClusterIP |
| Port Forwarding | Successful |
| Kubernetes API Prediction | Successful |
| HPA Configuration | Successfully created |

### Prediction Results

| Environment | Conversion Probability |
|---|---|
| Local Docker | 0.769799 |
| Kubernetes | 0.769799 |

Both environments returned the same prediction probability, confirming that the deployed Kubernetes API produced consistent results.

### Horizontal Pod Autoscaler

| Configuration | Value |
|---|---|
| Minimum Replicas | 1 |
| Maximum Replicas | 3 |
| CPU Utilization Target | 20% |
| Current CPU Metrics | Unknown |

The HPA resource was created successfully. However, CPU metrics were unavailable in the local cluster, so automatic scaling behavior was not verified.

---

# Key Learning Outcomes

After completing Module 10 and its homework, I gained practical experience in:

1. Understanding model-serving architectures and the role of TensorFlow Serving.
2. Using Docker to package machine learning applications.
3. Understanding Kubernetes components such as Pods, Deployments, and Services.
4. Deploying a machine learning API to a local Kubernetes cluster.
5. Accessing a Kubernetes application through port forwarding.
6. Configuring Horizontal Pod Autoscaling.
7. Understanding how Kubernetes supports scalable machine learning deployment.

## Personal Reflection

One of the most useful lessons from this module was learning how to move a machine learning API from a local Docker container into a Kubernetes environment.

By completing the homework, I gained a better understanding of how Kubernetes Deployments, Pods, and Services work together to run and expose machine learning applications.

The module also introduced the importance of separating preprocessing from model inference and managing application scalability.

These concepts provide a foundation for deploying more complex machine learning systems in the future.

---

## Acknowledgment

This learning note is based on **Machine Learning Zoomcamp 2026**, organized by DataTalks.Club.

The homework uses the lead-scoring API and Kubernetes configuration provided in the course materials.

This document summarizes the module concepts, practical exercises, and learning outcomes.
