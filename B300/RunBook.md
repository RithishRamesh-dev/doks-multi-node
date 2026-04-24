# DOKS NVIDIA multi-node GPU MPIJob

# Introduction

This document will walk through the concepts, prerequisites, and practical steps required to run a multi-node GPU training workload on DOKS. It will cover how to prepare GPU-enabled node pools, configure the Kubernetes environment for distributed training frameworks, and launch training jobs that leverage GPUs across nodes. The goal is to provide a clear, step-by-step guide for practitioners who want to harness the power of distributed GPU training on DigitalOcean’s Kubernetes platform.

# Prerequisites

Create a DOKS cluster

1. Go to the DOKS [cluster creation page](https://amd.digitalocean.com/kubernetes/clusters/new)   
2. Select the region that supports multi node GPUs (NYC2)  
3. Select the GPU tab under the *Choose cluster capacity* section   
4. Pick a GPU machine type (e.g *gpu-b300x8-2304gb-fabric-contracted*)  
5. Pick a node plan   
6. Select the number of nodes  
7. Add another node pool with either *Shared CPU* or *Dedicated CPU*  
8. Click on the *Create kubernetes cluster* blue button  
9. Wait until the cluster completed the bootstrapping process

## **Step 1: Install Multus CNI**

Multus CNI enables pods to attach to multiple network interfaces, providing direct access to high-speed RoCE/InfiniBand fabrics.

### **Install Multus**

Use the "thick daemonset" installation method:

```shell
kubectl apply -f https://raw.githubusercontent.com/k8snetworkplumbingwg/multus-cni/master/deployments/multus-daemonset-thick.yml
```

### **Verify Installation**

```shell
kubectl get pods -n kube-system | grep multus
```

For detailed installation instructions, see: 

[https://github.com/k8snetworkplumbingwg/multus-cni/blob/master/docs/how-to-use.md\#install-multus](https://github.com/k8snetworkplumbingwg/multus-cni/blob/master/docs/how-to-use.md#install-multus)

## **Step 2: Create Network Attachment Definitions**

Create network attachment definitions for each fabric interface on your nodes. These definitions map host network devices to pod interfaces.

Create a file named `network-attachments.yaml`:

File Attached in the link here: [B300 DOKS Multi Node Testing](https://docs.google.com/document/d/1kgi2naZjOvSOYKCr2VerJGmRT1vNmUmFnLmn8JkyMH8/edit?tab=t.mf7p7cyjbuuy)

```

```

### **Identify Your Fabric Interfaces**

Before applying, verify the actual interface names on your nodes:

```shell
# SSH to a worker node or exec into a pod
kubectl exec <worker-pod> -- ip link show

# Look for RoCE/InfiniBand interfaces (typically named fabric*, ib*, roce*, etc.)
```

### **Apply Network Attachments**

```shell
kubectl apply -f network-attachments.yaml
```

### **Verify Network Attachments**

```shell
kubectl get network-attachment-definitions
```

## **Step 3: Install Kubeflow MPI Operator**

```shell
# Install MPI Operator
kubectl apply -f https://raw.githubusercontent.com/kubeflow/mpi-operator/v0.4.0/deploy/v2beta1/mpi-operator.yaml

# Verify installation
kubectl get pods -n mpi-operator
```

## **Step 5: Create MPIJob Manifest with Multus**

Run the MPIJob 

File attached here: [B300 DOKS Multi Node Testing](https://docs.google.com/document/d/1kgi2naZjOvSOYKCr2VerJGmRT1vNmUmFnLmn8JkyMH8/edit?tab=t.uy86ijgs7732)

```


```

```sql
kubectl apply -f mpijob-multus-nvidia-b300x8.yaml
```

Wait until the job is completed. The size of the image is quite considerable so it might take some time to get them running on all nodes. You will see 2 pods and 1 launcher (*nccltest-launcher-\<characters\>*, *nccltest-launcher-0* & *nccltest-launcher-1*). You can view that information using the following command. 

```shell
kubectl get pods
```

Wait until the *nccltest-launcher-\<characters\>* pod is in the *Completed* state.

Look at the logs of the launcher pod. You should see average bus bandwidth of **\+800Gb/s**  

```shell
kubectl logs -f mpi-multus-nvidia-launcher
```

You can also go into each GPU worker machine and run *rdma stat* to double check that the RDMA read and write counters are going up for all mlx5\_\[0-7\]/1 links. You can check the counter before and after running the MPIJob.  

## Sample Result:

```
# Collective test starting: all_reduce_perf
# nThread 1 nGpus 1 minBytes 1073741824 maxBytes 17179869184 step: 2(factor) warmup iters: 5 iters: 200 agg iters: 1 validation: 1 graph: 0
#
# Using devices
#  Rank  0 Group  0 Pid    180 on mpi-multus-nvidia-worker-0 device  0 [0000:85:00] NVIDIA B300 SXM6 AC
#  Rank  1 Group  0 Pid    181 on mpi-multus-nvidia-worker-0 device  1 [0000:8d:00] NVIDIA B300 SXM6 AC
#  Rank  2 Group  0 Pid    182 on mpi-multus-nvidia-worker-0 device  2 [0000:95:00] NVIDIA B300 SXM6 AC
#  Rank  3 Group  0 Pid    183 on mpi-multus-nvidia-worker-0 device  3 [0000:9d:00] NVIDIA B300 SXM6 AC
#  Rank  4 Group  0 Pid    186 on mpi-multus-nvidia-worker-0 device  4 [0000:a5:00] NVIDIA B300 SXM6 AC
#  Rank  5 Group  0 Pid    190 on mpi-multus-nvidia-worker-0 device  5 [0000:ad:00] NVIDIA B300 SXM6 AC
#  Rank  6 Group  0 Pid    193 on mpi-multus-nvidia-worker-0 device  6 [0000:b5:00] NVIDIA B300 SXM6 AC
#  Rank  7 Group  0 Pid    196 on mpi-multus-nvidia-worker-0 device  7 [0000:bd:00] NVIDIA B300 SXM6 AC
#  Rank  8 Group  0 Pid    179 on mpi-multus-nvidia-worker-1 device  0 [0000:85:00] NVIDIA B300 SXM6 AC
#  Rank  9 Group  0 Pid    180 on mpi-multus-nvidia-worker-1 device  1 [0000:8d:00] NVIDIA B300 SXM6 AC
#  Rank 10 Group  0 Pid    181 on mpi-multus-nvidia-worker-1 device  2 [0000:95:00] NVIDIA B300 SXM6 AC
#  Rank 11 Group  0 Pid    182 on mpi-multus-nvidia-worker-1 device  3 [0000:9d:00] NVIDIA B300 SXM6 AC
#  Rank 12 Group  0 Pid    184 on mpi-multus-nvidia-worker-1 device  4 [0000:a5:00] NVIDIA B300 SXM6 AC
#  Rank 13 Group  0 Pid    188 on mpi-multus-nvidia-worker-1 device  5 [0000:ad:00] NVIDIA B300 SXM6 AC
#  Rank 14 Group  0 Pid    190 on mpi-multus-nvidia-worker-1 device  6 [0000:b5:00] NVIDIA B300 SXM6 AC
#  Rank 15 Group  0 Pid    194 on mpi-multus-nvidia-worker-1 device  7 [0000:bd:00] NVIDIA B300 SXM6 AC
NCCL version 2.29.7+cuda13.2
#
#                                                              out-of-place                       in-place          
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)       
  1073741824     268435456     float     sum      -1   2981.1  360.18  675.34      0   2508.3  428.07  802.63      0
  2147483648     536870912     float     sum      -1   4876.7  440.36  825.68      0   4833.8  444.26  832.99      0
  4294967296    1073741824     float     sum      -1   9182.8  467.72  876.97      0   9208.2  466.43  874.55      0
  8589934592    2147483648     float     sum      -1    18385  467.22  876.05      0    18280  469.91  881.07      0
 17179869184    4294967296     float     sum      -1    36334  472.83  886.56      0    36477  470.98  883.08      0
# Out of bounds values : 0 OK
# Avg bus bandwidth    : 841.493 
#
# Collective test concluded: all_reduce_perf

```

