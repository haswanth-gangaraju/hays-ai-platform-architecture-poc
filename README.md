# hays-ai-platform-architecture-poc

Enterprise AI platform architecture toolkit demonstrating AWS + Databricks platform design, MLflow model governance, Terraform IaC validation, IAM security patterns, and Lakehouse medallion architecture.

Built as a portfolio POC for the Hays **AI Platform Architect** contract role — £383/day, City of London (leading global insurance provider client).

---

## What It Demonstrates

| Class | Capability |
|---|---|
| `DatabricksPlatformDesigner` | Unity Catalog governance, Delta Lake schema evolution validation (breaking vs non-breaking), cluster sizing validation |
| `MLflowPlatformRegistry` | Model governance gates, lineage tracking, stage transitions (DEV→STAGING→PROD), audit trail, auto-archive |
| `TerraformPlanValidator` | IaC drift detection, compliance rule enforcement (S3/IAM/Databricks), monthly cost estimation |
| `AWSPlatformArchitect` | IAM policy design, security validation (HIGH/MEDIUM findings), observability alarm coverage, least-privilege generation |
| `LakehouseArchitectureDesigner` | Medallion layer registration, data contracts, quality rules (NOT_NULL/UNIQUE/RANGE/RI), SLA validation |

---

## Project Structure

```
hays-ai-platform-architecture-poc/
├── src/
│   └── ai_platform_architecture.py   # Core platform toolkit (5 classes)
├── tests/
│   ├── conftest.py
│   └── test_ai_platform_architecture.py   # 54 tests — all passing
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

Expected output: **54 passed**

---

## Key Patterns

### Databricks — Unity Catalog + Schema Evolution

```python
designer = DatabricksPlatformDesigner()
designer.register_catalog("ml_catalog", owner="mlops_team")
designer.register_table(CatalogTable("ml_catalog", "features", "user_features",
                                     {"user_id": "STRING", "spend": "DOUBLE"}))

# Governance: grant least-privilege access
designer.grant_privilege("data_scientist", "ml_catalog", "features", "user_features",
                         CatalogPrivilege.READ)

# Schema evolution validation
result = designer.validate_schema_evolution(
    "ml_catalog.features.user_features",
    {"user_id": "STRING", "spend": "DOUBLE"},
    {"user_id": "STRING", "spend": "DOUBLE", "tenure_days": "INT"}
)
# compatible=True (ADD_COLUMN is non-breaking)

result = designer.validate_schema_evolution(
    "ml_catalog.features.user_features",
    {"user_id": "STRING", "spend": "DOUBLE"},
    {"user_id": "STRING"}  # DROP spend
)
# compatible=False, breaking_changes=[{type: COLUMN_DROPPED, column: spend}]
```

### MLflow — Governance Gate + Stage Transitions

```python
registry = MLflowPlatformRegistry(require_governance_approval=True)

model = RegisteredModel(
    name="risk_model", version="2.0", stage=ModelStage.DEVELOPMENT,
    lineage=ModelLineage(training_dataset="s3://ml/train_v4", ...),
    metrics={"accuracy": 0.93, "f1": 0.91}
)
registry.register_model(model)
registry.approve_governance("risk_model", "2.0", reviewer="mlops_lead")

# DEV → STAGING → PRODUCTION (auto-archives old prod)
registry.promote("risk_model", "2.0", ModelStage.STAGING, approver="mlops_lead")
registry.promote("risk_model", "2.0", ModelStage.PRODUCTION, approver="platform_lead")

report = registry.get_lineage_report("risk_model", "2.0")
# Includes: training_dataset, code_commit_sha, feature_store_version, data_version
```

### Terraform — Drift Detection + Compliance

```python
validator = TerraformPlanValidator()

# Register resource with actual vs planned config
r = TerraformResource(ResourceType.S3_BUCKET, "ml-data-bucket",
                      config={"versioning_enabled": False, "encryption": "AES256"},
                      planned_config={"versioning_enabled": True, "encryption": "AES256"})
validator.register_resource(r)

drift = validator.detect_drift("ml-data-bucket")
# drift.has_drift=True, drifted_fields=[{field: versioning_enabled, actual: False, planned: True}]

compliance = validator.check_compliance("ml-data-bucket")
# failed_rules=["S3_VERSIONING_REQUIRED"]
```

### AWS — IAM Security + Observability

```python
arch = AWSPlatformArchitect()

# Least-privilege policy generation
policy = arch.generate_least_privilege_policy(
    "databricks_reader",
    actions=["s3:GetObject", "s3:ListBucket"],
    resource_arns=["arn:aws:s3:::ml-data/*"]
)
result = arch.validate_policy(policy.policy_id)
# secure=True, findings=[]

# CloudWatch observability coverage
config = ObservabilityConfig(
    namespace="MLPlatform",
    metrics=["model_latency_p99", "error_rate", "throughput"],
    alarm_thresholds={"model_latency_p99": 500.0, "error_rate": 0.05, "throughput": 100.0},
    log_groups=["/ml/platform/inference"], dashboard_name="MLOps"
)
arch.create_observability_config(config)
coverage = arch.check_alarm_coverage("MLPlatform")
# coverage_pct=100.0
```

### Lakehouse — Medallion + Data Contracts

```python
lh = LakehouseArchitectureDesigner()

lh.register_table("bronze.raw.policy_events", MedallionLayer.BRONZE, {"id": "STRING"})
lh.register_table("silver.clean.policy_events", MedallionLayer.SILVER, {"id": "STRING"})
lh.register_table("gold.agg.daily_claims", MedallionLayer.GOLD, {"date": "DATE"})

# Validate medallion chain
result = lh.validate_medallion_progression(
    "bronze.raw.policy_events",
    "silver.clean.policy_events",
    "gold.agg.daily_claims"
)
# valid=True

# Data contract with quality rules + SLA
contract = DataContract(
    contract_id="silver_claims", source_table="bronze.raw.policy_events",
    target_table="silver.clean.policy_events", layer=MedallionLayer.SILVER,
    quality_rules=[
        {"rule": "NOT_NULL", "column": "policy_id", "params": {"null_count": 0}},
        {"rule": "UNIQUE", "column": "event_id", "params": {"duplicate_count": 0}},
        {"rule": "RANGE_CHECK", "column": "claim_amount",
         "params": {"min": 0, "max": 1000000, "out_of_range_count": 0}},
    ],
    sla_hours=6.0
)
lh.register_contract(contract)
validation = lh.validate_contract("silver_claims", actual_hours_elapsed=4.5)
# compliant=True, sla_met=True
```

---

## Role Alignment

This POC directly maps to the Hays AI Platform Architect JD:

- **AWS cloud architecture** — IAM policy design, S3/EMR/Lambda security, CloudWatch observability
- **Databricks platform** — Unity Catalog governance, Delta Lake schema evolution, cluster configuration
- **MLOps & ML lifecycle** — MLflow governance gates, lineage tracking, stage transitions, audit trail
- **Terraform/IaC** — Drift detection, compliance validation, cost estimation
- **Lakehouse architecture** — Medallion layer design, data contracts, quality rules, SLA monitoring
- **HLD/LLD documentation** — Architecture patterns codified as validated, executable design artefacts

---

## Author

Haswanth Varma Gangaraju — [github.com/haswanth-gangaraju](https://github.com/haswanth-gangaraju)
