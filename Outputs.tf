output "agent_service_account_email" {
  description = "Email of the provisioned least-privilege runtime service account."
  value       = google_service_account.agent_runtime_sa.email
}

output "firestore_database_name" {
  description = "Provisioned Cloud Firestore Native database backing IT assets, tickets, and memories."
  value       = google_firestore_database.it_ops_state_db.name
}

output "webhook_secret_resource_id" {
  description = "Secret Manager resource ID injected at runtime without hardcoding credentials."
  value       = google_secret_manager_secret.ticket_webhook_token.id
}
