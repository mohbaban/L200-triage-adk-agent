variable "project_id" {
  description = "Target Google Cloud Project ID for deploying the Enterprise IT Ops Agent."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region for Vertex AI Agent Runtime and Cloud Firestore."
  type        = string
  default     = "us-central1"
}

variable "agent_service_account_id" {
  description = "Dedicated least-privilege IAM Service Account ID for runtime execution."
  type        = string
  default     = "enterprise-it-ops-agent-sa"
}

variable "webhook_secret_id" {
  description = "Secret Manager secret identifier storing the downstream IT ticket webhook token."
  type        = string
  default     = "it-ops-ticket-webhook-token"
}
