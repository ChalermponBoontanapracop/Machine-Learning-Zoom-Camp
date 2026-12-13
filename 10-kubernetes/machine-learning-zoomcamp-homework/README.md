# Machine Learning Zoomcamp — Homework

This repository contains my hands-on practice for the Machine Learning Zoomcamp 2026 course.

## Overview

The repository focuses on deploying a machine learning model as an API using Docker and Kubernetes.

The exercises cover two modules:

### Module 5 — Model Deployment

- Building a Docker image for a lead-scoring API.
- Running the API locally using Docker.
- Testing predictions with a Python client.
- Working with a trained machine learning pipeline.

### Module 10 — Kubernetes and Model Serving

- Creating a local Kubernetes cluster using kind.
- Loading a Docker image into the cluster.
- Deploying the machine learning API using Kubernetes Deployment.
- Exposing the API through a ClusterIP Service.
- Testing predictions using port forwarding.
- Configuring a Horizontal Pod Autoscaler (HPA).

## Tools and Technologies

- Python
- Docker
- Kubernetes
- kind
- kubectl
- YAML
- REST API

## Homework 10 — Results

The lead-scoring API was successfully deployed and tested locally using Kubernetes.

| Test | Result |
|---|---|
| Local Docker prediction | 0.769799 |
| Kubernetes prediction | 0.769799 |
| Prediction consistency | Passed |
| Kubernetes Deployment | Successful |
| Kubernetes Service | ClusterIP |
| HPA minimum replicas | 1 |
| HPA maximum replicas | 3 |

## Repository Structure

- `05-deployment/` — Lead-scoring model API and Docker configuration.
- `10-kubernetes/` — Kubernetes Deployment, Service, and HPA configurations.

## Acknowledgment

This project is based on the Machine Learning Zoomcamp 2026 homework materials by DataTalks.Club.

The original course materials provide the model, application code, and Kubernetes configuration used in these exercises. This repository documents my deployment practice and learning process.