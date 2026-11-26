"""
build_day86/module04_cloud_kubernetes.py
Part 4: Cloud Architecture and Deployment
Chapters 8, 9, and 10:
- Chapter 8: Cloud Computing for AI Applications
- Chapter 9: Deploying AI Agents to Cloud Infrastructure
- Chapter 10: Kubernetes for Scalable AI Systems
"""

def get_cells():
    cells = []

    # Markdown Part 4 Intro & Chapter 8
    cells.append(('markdown', r"""---
# PART 4 — CLOUD ARCHITECTURE AND DEPLOYMENT

## Chapter 8: Cloud Computing for AI Applications

### 8.1 The Cloud Service Continuum
Modern enterprise AI infrastructure spans three primary cloud service models:

1. **Infrastructure as a Service (IaaS)**:
   - Provides raw compute instances (VMs), block storage, and virtual private clouds (VPCs).
   - *Examples*: AWS EC2, GCP Compute Engine, Azure Virtual Machines.
   - *Best For*: Custom high-performance computing, self-hosted LLM clusters, custom kernel modifications.
   - *Trade-off*: Maximum operational control, but requires managing OS patching, security hardening, and backups.

2. **Platform as a Service (PaaS)**:
   - Abstraction over underlying servers; developers deploy container images or code directly.
   - *Examples*: AWS ECS / Fargate, Google Cloud Run, Azure Container Apps.
   - *Best For*: Web APIs and containerized microservices without Kubernetes management overhead.
   - *Trade-off*: Simplified operations; less control over low-level network tuning.

3. **Software as a Service (SaaS)**:
   - Turnkey managed software solutions accessible via APIs or web browsers.
   - *Examples*: OpenAI Platform, Anthropic API, Pinecone Vector Cloud, Datadog.
   - *Best For*: Offloading non-differentiating capabilities (LLM token inference, managed vector search).

```
+----------------------------------------------------------------------------------------------------+
|                                    CLOUD SERVICE MODEL CONTROL MATRIX                              |
|                                                                                                    |
|  Layer               | On-Premises | IaaS (EC2/GCE) | PaaS (Cloud Run) | Serverless (Lambda)       |
|  :------------------ | :---------- | :------------- | :--------------- | :------------------------ |
|  Application Code    | Customer    | Customer       | Customer         | Customer                  |
|  Agent Orchestration | Customer    | Customer       | Customer         | Customer                  |
|  Data & Persistence  | Customer    | Customer       | Managed Service  | Managed Service           |
|  Runtime (Python)    | Customer    | Customer       | Customer (Docker)| Cloud Provider            |
|  Operating System    | Customer    | Customer       | Cloud Provider   | Cloud Provider            |
|  Virtualization      | Customer    | Cloud Provider | Cloud Provider   | Cloud Provider            |
|  Physical Servers    | Customer    | Cloud Provider | Cloud Provider   | Cloud Provider            |
+----------------------------------------------------------------------------------------------------+
```

---

### 8.2 Major Cloud Providers Comparison for Agentic AI

| Capability Domain | Amazon Web Services (AWS) | Microsoft Azure | Google Cloud Platform (GCP) |
| :--- | :--- | :--- | :--- |
| **Container Orchestration** | Elastic Kubernetes Service (EKS), ECS | Azure Kubernetes Service (AKS), ACA | Google Kubernetes Engine (GKE), Cloud Run |
| **Serverless Compute** | AWS Lambda, AWS Fargate | Azure Functions, Container Apps | Google Cloud Functions, Cloud Run |
| **Relational Database** | Amazon Aurora PostgreSQL, RDS | Azure Database for PostgreSQL | Cloud SQL for PostgreSQL, AlloyDB |
| **Distributed Caching** | Amazon ElastiCache (Redis) | Azure Cache for Redis | Memorystore for Redis |
| **Task Queue / Streaming**| Amazon SQS, Amazon SNS, Amazon MSK | Azure Service Bus, Event Hubs | Google Cloud Pub/Sub, Managed Kafka |
| **Object Storage** | Amazon S3 | Azure Blob Storage | Google Cloud Storage (GCS) |
| **Vector Search / AI** | Amazon OpenSearch Serverless, Bedrock | Azure AI Search, Azure OpenAI | Vertex AI Vector Search, Gemini API |
| **IAM & Secrets** | AWS IAM, AWS Secrets Manager | Microsoft Entra ID, Key Vault | Google Cloud IAM, Secret Manager |
| **Observability** | Amazon CloudWatch, AWS X-Ray | Azure Monitor, Application Insights | Google Cloud Operations Suite (Stackdriver) |

---

### 8.3 Cloud Cost Architecture: Hypothetical Economics
When deploying an agent platform serving 10,000 active daily tasks, infrastructure expenditures typically distribute across four primary cost centers (hypothetical baseline model):

$$\text{Total Cloud Cost} = \text{Compute (API + Workers)} + \text{Persistence (DB + Cache + S3)} + \text{Networking} + \text{Model Inferences}$$

- **Compute**: 3 API instances ($2 \times vCPU, 4GB RAM) + auto-scaling worker nodes.
- **Persistence**: Managed Multi-AZ PostgreSQL instance + managed Redis cluster.
- **Egress / Ingress**: Network bandwidth between external users, internal VPC services, and model APIs.
- **Token Inferences**: Variable cost tied directly to LLM provider token consumption.
"""))

    # Chapter 9 Markdown: Deploying AI Agents to Cloud Infrastructure
    cells.append(('markdown', r"""---
## Chapter 9: Deploying AI Agents to Cloud Infrastructure

### 9.1 Seven Enterprise Deployment Patterns
Selecting an infrastructure architecture requires balancing operational complexity against flexibility:

1. **Virtual Machine Deployment (IaaS)**: Deploying Python systemd services directly onto EC2 or Azure VMs. Simple for single-node deployments; poor autoscaling and maintenance overhead.
2. **Container-Based Host Deployment**: Running Docker Compose on a single VM. Excellent for early staging and internal tools; single point of failure (SPOF).
3. **Managed Container Services (PaaS - Cloud Run / ECS Fargate)**: Serverless container execution without VM management. Automatically scales HTTP containers to zero. Ideal for stateless API gateways.
4. **Kubernetes Cluster Deployment (EKS / GKE / AKS)**: Declarative multi-container orchestration. Industry standard for high-throughput, polyglot enterprise platforms requiring custom autoscaling and service meshes.
5. **Serverless Function Deployment (Lambda)**: Event-triggered agent steps. Limited by cold starts, 15-minute execution limits, and non-durable memory.
6. **Managed API Gateway Pattern**: Combining Cloudflare / AWS API Gateway with private VPC backends to provide enterprise DDoS mitigation and edge token caching.
7. **Decoupled Worker Pool Pattern**: Running API ingestion on low-cost burstable instances while executing long-running agent reasoning loops on Spot/Preemptible worker pools, yielding up to 70% compute cost reductions.

---

### 9.2 Agentic AI Operations Assistant: Cloud Topology

```mermaid
flowchart TD
    subgraph Public_Internet["Public Edge Layer"]
        Client([Client Browser / CLI]) --> Route53[DNS: Route53 / Cloudflare]
        Route53 --> WAF[Web Application Firewall & DDoS Shield]
        WAF --> ALB[Application Load Balancer / Ingress Controller]
    end

    subgraph Private_VPC["Private Cloud VPC (10.0.0.0/16)"]
        subgraph Public_Subnets["DMZ Subnets (Multi-AZ)"]
            ALB --> NAT[NAT Gateways (AZ-a / AZ-b)]
        end

        subgraph Private_Compute["Compute Subnets (Kubernetes / EKS)"]
            ALB --> APISvc[FastAPI Gateway Pods (Deployment)]
            APISvc --> TaskBroker[(Managed Redis Broker)]
            TaskBroker --> WorkerPool[Agent Worker Pods (Deployment)]
            WorkerPool --> SupervisorPod[Supervisor & Dynamic Planner]
            SupervisorPod --> ToolExecPod[Sandboxed Tool Pods]
        end

        subgraph Private_Data["Data Subnets (Isolated Tier)"]
            APISvc <--> AuroraDB[(Multi-AZ PostgreSQL: Aurora)]
            WorkerPool <--> AuroraDB
            WorkerPool <--> VectorIndex[(Managed Vector Database)]
            WorkerPool --> S3Bucket[(Object Storage: S3 Reports)]
        end
    end

    subgraph External_SaaS["External Model Providers"]
        WorkerPool -->|HTTPS Outbound via NAT| OpenAI[LLM Provider A: Fast Model]
        WorkerPool -->|HTTPS Outbound via NAT| Anthropic[LLM Provider B: Deep Reasoning]
    end
```
"""))

    # Chapter 10 Markdown & Code: Kubernetes for Scalable AI Systems
    cells.append(('markdown', r"""---
## Chapter 10: Kubernetes for Scalable AI Systems

### 10.1 Core Kubernetes Primitives
**Kubernetes (K8s)** is an open-source container orchestration engine that automates the deployment, scaling, healing, and management of containerized workloads:

- **Cluster**: A set of worker machines (nodes) that run containerized applications managed by a control plane.
- **Node**: A physical or virtual server in the cluster running kubelet, kube-proxy, and the container runtime.
- **Pod**: The smallest deployable computing unit in Kubernetes; encapsulates one or more co-located containers sharing storage and network.
- **Deployment**: A declarative controller managing Pod replication, zero-downtime rolling updates, and automated rollbacks.
- **Service**: An abstract REST endpoint providing durable internal IP address and DNS routing across dynamic Pod replicas.
- **ConfigMap & Secret**: Decouples non-confidential configuration (ConfigMap) and sensitive credentials (Secret) from container images.
- **PersistentVolume (PV) & PVC**: Decouples physical block/NFS storage from Pod lifecycles.
- **Ingress**: Manages external HTTP/HTTPS routing into cluster Services, terminating TLS.
- **Horizontal Pod Autoscaler (HPA)**: Automatically adjusts Pod replica counts based on observed CPU, memory, or custom queue metrics.
- **Probes**:
  - `livenessProbe`: Verifies if the container is healthy; restarts container upon failure.
  - `readinessProbe`: Verifies if the container is ready to accept user traffic; drops container from Service endpoints if failing.

---

### 10.2 Production Kubernetes Manifests
Below are production-ready Kubernetes YAML manifests for the Agentic AI platform:
"""))

    cells.append(('markdown', r"""```yaml
# ==============================================================================
# 1. ConfigMap: Non-confidential application configuration
# ==============================================================================
apiVersion: v1
kind: ConfigMap
metadata:
  name: agent-app-config
  namespace: agentic-production
data:
  APP_ENV: "production"
  LOG_LEVEL: "INFO"
  API_PORT: "8000"
  MAX_WORKER_CONCURRENCY: "8"
---
# ==============================================================================
# 2. Secret: Base64-encoded credentials (template)
# ==============================================================================
apiVersion: v1
kind: Secret
metadata:
  name: agent-app-secrets
  namespace: agentic-production
type: Opaque
stringData:
  DATABASE_URL: "postgresql://agent_admin:SuperSecretPassword@postgres-service:5432/agent_prod"
  LLM_API_KEY: "sk-enterprise-live-api-key-redacted"
---
# ==============================================================================
# 3. PersistentVolumeClaim: Durable storage for task outputs & local cache
# ==============================================================================
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: agent-data-pvc
  namespace: agentic-production
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 20Gi
---
# ==============================================================================
# 4. Deployment: Stateless API Gateway Service
# ==============================================================================
apiVersion: apps/v1
kind: Deployment
metadata:
  name: agent-api-deployment
  namespace: agentic-production
  labels:
    app: agent-platform
    component: api-gateway
spec:
  replicas: 3
  selector:
    matchLabels:
      app: agent-platform
      component: api-gateway
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  template:
    metadata:
      labels:
        app: agent-platform
        component: api-gateway
    spec:
      containers:
        - name: api-container
          image: enterprise-registry.ai/agent-platform:v1.0.0
          imagePullPolicy: IfNotPresent
          ports:
            - containerPort: 8000
          envFrom:
            - configMapRef:
                name: agent-app-config
            - secretRef:
                name: agent-app-secrets
          resources:
            requests:
              cpu: "500m"
              memory: "512Mi"
            limits:
              cpu: "1000m"
              memory: "1024Mi"
          livenessProbe:
            httpGet:
              path: /api/v1/health
              port: 8000
            initialDelaySeconds: 15
            periodSeconds: 20
          readinessProbe:
            httpGet:
              path: /api/v1/health
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 10
---
# ==============================================================================
# 5. Service: ClusterIP for API Pods
# ==============================================================================
apiVersion: v1
kind: Service
metadata:
  name: agent-api-service
  namespace: agentic-production
spec:
  type: ClusterIP
  selector:
    app: agent-platform
    component: api-gateway
  ports:
    - port: 80
      targetPort: 8000
---
# ==============================================================================
# 6. HorizontalPodAutoscaler (HPA): Auto-scales API based on CPU utilization
# ==============================================================================
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: agent-api-hpa
  namespace: agentic-production
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: agent-api-deployment
  minReplicas: 3
  maxReplicas: 15
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
```
"""))

    # Chapter 10 Code: Local Python Simulation of Kubernetes Pod Lifecycle and Autoscaler
    cells.append(('markdown', r"""### 10.3 Python Simulation: Kubernetes Autoscaler and Rolling Update Engine
To understand Kubernetes orchestration without a running cluster, we implement a complete controller simulation demonstrating:
- **Health Probing**: Executing simulated liveness/readiness probes and evicting failing pods.
- **Dynamic Autoscaling**: Scaling replicas up and down according to observed utilization.
- **Zero-Downtime Rolling Updates**: Replacing version `v1` pods with version `v2` without dropping traffic.
"""))

    cells.append(('code', r'''"""
Chapter 10: Kubernetes Orchestration Simulator
Simulates: Pod lifecycle, Liveness/Readiness probes, HPA autoscaling, and Rolling Updates.
"""
from typing import List, Dict, Any
import time
import random

class SimulatedPod:
    """Represents an isolated Kubernetes Pod instance."""
    def __init__(self, pod_id: str, version: str, cpu_capacity: float = 1.0):
        self.pod_id = pod_id
        self.version = version
        self.cpu_capacity = cpu_capacity
        self.current_cpu_load = 0.2
        self.is_alive = True
        self.is_ready = True
        self.created_at = time.time()

    def check_liveness(self) -> bool:
        return self.is_alive

    def check_readiness(self) -> bool:
        return self.is_alive and self.is_ready and (self.current_cpu_load < 0.95)

class KubernetesDeploymentSimulator:
    """Manages Pod replicas, autoscaling, and rolling update strategies."""
    def __init__(self, name: str, initial_replicas: int = 3, version: str = "v1.0.0"):
        self.name = name
        self.target_version = version
        self.pods: List[SimulatedPod] = [
            SimulatedPod(f"{name}-{version}-{i}", version) for i in range(initial_replicas)
        ]
        self.min_replicas = 2
        self.max_replicas = 8
        self.target_cpu_utilization = 0.70

    def get_healthy_ready_pods(self) -> List[SimulatedPod]:
        return [p for p in self.pods if p.check_readiness()]

    def autoscale_step(self, average_load: float):
        """Simulates Horizontal Pod Autoscaler (HPA) algorithm: Desired = ceil(Current * (CurrentMetric / TargetMetric))"""
        current_count = len(self.pods)
        # Apply current load to all active pods
        for p in self.pods:
            p.current_cpu_load = average_load

        # Calculate required pod count
        ratio = average_load / self.target_cpu_utilization
        desired_count = max(self.min_replicas, min(self.max_replicas, int(round(current_count * ratio))))
        
        if desired_count > current_count:
            # Scale Out
            for i in range(desired_count - current_count):
                new_id = f"{self.name}-{self.target_version}-{random.randint(100, 999)}"
                self.pods.append(SimulatedPod(new_id, self.target_version))
            print(f"[HPA Scale-Out] High CPU ({average_load*100:.0f}%). Scaled from {current_count} -> {desired_count} Pods.")
        elif desired_count < current_count:
            # Scale In
            num_to_remove = current_count - desired_count
            self.pods = self.pods[:-num_to_remove]
            print(f"[HPA Scale-In] Low CPU ({average_load*100:.0f}%). Scaled from {current_count} -> {desired_count} Pods.")
        else:
            print(f"[HPA Stable] CPU ({average_load*100:.0f}%) matches target. Maintaining {current_count} Pods.")

    def perform_rolling_update(self, new_version: str):
        """Simulates zero-downtime rolling update (maxSurge=1, maxUnavailable=0)."""
        print(f"\n--- Initiating Zero-Downtime Rolling Update: {self.target_version} -> {new_version} ---")
        self.target_version = new_version
        old_pods = list(self.pods)
        new_pods = []

        # Replace one by one
        for i, old_pod in enumerate(old_pods):
            new_pod = SimulatedPod(f"{self.name}-{new_version}-roll-{i}", new_version)
            self.pods.append(new_pod)  # Surge +1
            new_pods.append(new_pod)
            
            # Remove old pod once new pod passes readiness probe
            if new_pod.check_readiness():
                self.pods.remove(old_pod)
            
            current_versions = [p.version for p in self.pods]
            print(f"  Step {i+1}: Active Pods = {len(self.pods)} | Versions = {current_versions}")

        print(f"[*] Rolling update completed successfully. All Pods running {new_version}.\n")

# Run Orchestration Simulation
k8s = KubernetesDeploymentSimulator("agent-api", initial_replicas=3, version="v1.0.0")
print(f"[*] Initial Deployment: {len(k8s.pods)} pods running {k8s.target_version}")

# 1. Simulate Traffic Spike (Autoscaling)
k8s.autoscale_step(average_load=0.88)
# 2. Simulate Traffic Drop
k8s.autoscale_step(average_load=0.35)
# 3. Simulate Zero-Downtime Rolling Update to v2.0.0
k8s.perform_rolling_update(new_version="v2.0.0")
'''))

    return cells
