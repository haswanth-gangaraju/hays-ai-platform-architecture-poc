"""
Hays AI Platform Architecture POC
Demonstrates: enterprise-grade AI platform design patterns for AWS + Databricks —
  DatabricksPlatformDesigner (Unity Catalog, Delta Lake schema evolution, cluster config),
  MLflowPlatformRegistry (model governance, lineage, stage transitions, HLD artefacts),
  TerraformPlanValidator (IaC drift detection, resource compliance, cost estimation),
  AWSPlatformArchitect (IAM policy design, cost optimisation, observability, security),
  LakehouseArchitectureDesigner (medallion layers, data contracts, governance policies).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# DatabricksPlatformDesigner — Unity Catalog, Delta Lake, cluster configuration
# ---------------------------------------------------------------------------

class CatalogPrivilege(Enum):
    READ = "READ"
    WRITE = "WRITE"
    CREATE = "CREATE"
    MANAGE = "MANAGE"
    ALL_PRIVILEGES = "ALL_PRIVILEGES"


class DeltaChangeType(Enum):
    ADD_COLUMN = "ADD_COLUMN"
    DROP_COLUMN = "DROP_COLUMN"
    TYPE_CHANGE = "TYPE_CHANGE"
    RENAME_COLUMN = "RENAME_COLUMN"
    ADD_CONSTRAINT = "ADD_CONSTRAINT"


@dataclass
class CatalogTable:
    catalog: str
    schema: str
    name: str
    columns: dict[str, str]  # col_name -> data_type
    partition_columns: list[str] = field(default_factory=list)
    owner: str = ""
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class SchemaEvolutionResult:
    table: str
    changes: list[dict]
    breaking_changes: list[dict]
    compatible: bool


@dataclass
class ClusterConfig:
    cluster_id: str
    node_type: str
    min_workers: int
    max_workers: int
    autoscale_enabled: bool = True
    spark_conf: dict[str, str] = field(default_factory=dict)
    init_scripts: list[str] = field(default_factory=list)


class DatabricksPlatformDesigner:
    """
    Designs and validates Databricks platform configurations:
    Unity Catalog governance, Delta Lake schema evolution validation,
    cluster sizing, and workspace access policies.
    """

    def __init__(self):
        self._catalogs: dict[str, dict] = {}        # catalog -> {schemas: {schema: {tables}}}
        self._access_grants: list[dict] = []
        self._clusters: dict[str, ClusterConfig] = {}
        self._evolution_log: list[SchemaEvolutionResult] = []

    def register_catalog(self, catalog: str, owner: str = "admin") -> None:
        if catalog not in self._catalogs:
            self._catalogs[catalog] = {"owner": owner, "schemas": {}}

    def register_table(self, table: CatalogTable) -> None:
        cat = self._catalogs.setdefault(table.catalog, {"owner": "admin", "schemas": {}})
        schemas = cat["schemas"]
        if table.schema not in schemas:
            schemas[table.schema] = {}
        schemas[table.schema][table.name] = table

    def grant_privilege(self, principal: str, catalog: str, schema: Optional[str],
                        table: Optional[str], privilege: CatalogPrivilege) -> dict:
        """Grant a Unity Catalog privilege to a principal."""
        grant = {
            "principal": principal,
            "catalog": catalog,
            "schema": schema,
            "table": table,
            "privilege": privilege.value,
            "scope": "table" if table else ("schema" if schema else "catalog"),
        }
        self._access_grants.append(grant)
        return grant

    def validate_schema_evolution(self, table_fqn: str, current_schema: dict[str, str],
                                   new_schema: dict[str, str]) -> SchemaEvolutionResult:
        """
        Validate Delta Lake schema evolution.
        Identifies breaking vs non-breaking changes.
        Breaking: DROP_COLUMN, TYPE_CHANGE (narrowing), RENAME_COLUMN
        Non-breaking: ADD_COLUMN, ADD_CONSTRAINT
        """
        changes = []
        breaking = []

        # Detect drops and type changes
        for col, dtype in current_schema.items():
            if col not in new_schema:
                change = {"type": DeltaChangeType.DROP_COLUMN.value, "column": col, "old_type": dtype}
                changes.append(change)
                breaking.append(change)
            elif new_schema[col] != dtype:
                change = {"type": DeltaChangeType.TYPE_CHANGE.value, "column": col,
                          "old_type": dtype, "new_type": new_schema[col]}
                changes.append(change)
                # Type changes to wider types are non-breaking (INT -> LONG), narrowing is breaking
                wider = self._is_widening_cast(dtype, new_schema[col])
                if not wider:
                    breaking.append(change)

        # Detect additions
        for col, dtype in new_schema.items():
            if col not in current_schema:
                changes.append({"type": DeltaChangeType.ADD_COLUMN.value, "column": col, "new_type": dtype})

        result = SchemaEvolutionResult(
            table=table_fqn,
            changes=changes,
            breaking_changes=breaking,
            compatible=len(breaking) == 0
        )
        self._evolution_log.append(result)
        return result

    @staticmethod
    def _is_widening_cast(from_type: str, to_type: str) -> bool:
        """Check if a type change is a widening (safe) cast."""
        widening_map = {
            "INT": ["LONG", "FLOAT", "DOUBLE", "DECIMAL"],
            "LONG": ["DOUBLE", "DECIMAL"],
            "FLOAT": ["DOUBLE"],
            "SHORT": ["INT", "LONG", "FLOAT", "DOUBLE"],
            "BYTE": ["SHORT", "INT", "LONG"],
        }
        return to_type in widening_map.get(from_type.upper(), [])

    def register_cluster(self, config: ClusterConfig) -> ClusterConfig:
        self._clusters[config.cluster_id] = config
        return config

    def validate_cluster_config(self, cluster_id: str) -> dict:
        """Validate cluster sizing and autoscale configuration."""
        if cluster_id not in self._clusters:
            raise KeyError(f"Cluster '{cluster_id}' not registered")
        config = self._clusters[cluster_id]
        issues = []
        if config.min_workers < 1:
            issues.append("min_workers must be >= 1")
        if config.max_workers < config.min_workers:
            issues.append(f"max_workers ({config.max_workers}) < min_workers ({config.min_workers})")
        if not config.autoscale_enabled and config.min_workers != config.max_workers:
            issues.append("autoscale disabled but min/max workers differ — workers will be fixed at min")
        return {"cluster_id": cluster_id, "valid": len(issues) == 0, "issues": issues}

    def get_access_grants(self, principal: Optional[str] = None) -> list[dict]:
        if principal:
            return [g for g in self._access_grants if g["principal"] == principal]
        return list(self._access_grants)

    @property
    def evolution_log(self) -> list[SchemaEvolutionResult]:
        return list(self._evolution_log)


# ---------------------------------------------------------------------------
# MLflowPlatformRegistry — Model governance, lineage, stage transitions
# ---------------------------------------------------------------------------

class ModelStage(Enum):
    DEVELOPMENT = "DEVELOPMENT"
    STAGING = "STAGING"
    PRODUCTION = "PRODUCTION"
    ARCHIVED = "ARCHIVED"


class GovernanceStatus(Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass
class ModelLineage:
    training_dataset: str
    feature_store_version: str
    training_job_id: str
    code_commit_sha: str
    data_version: str


@dataclass
class RegisteredModel:
    name: str
    version: str
    stage: ModelStage
    lineage: ModelLineage
    metrics: dict[str, float] = field(default_factory=dict)
    governance_status: GovernanceStatus = GovernanceStatus.PENDING_REVIEW
    tags: dict[str, str] = field(default_factory=dict)
    audit_log: list[str] = field(default_factory=list)


class MLflowPlatformRegistry:
    """
    Enterprise MLflow model registry with governance gates,
    lineage tracking, stage transition rules, and audit trails.
    Implements HLD-compliant model promotion workflow.
    """

    def __init__(self, require_governance_approval: bool = True):
        self._models: dict[str, dict[str, RegisteredModel]] = {}  # name -> version -> model
        self.require_governance_approval = require_governance_approval
        self._audit_trail: list[dict] = []

    def register_model(self, model: RegisteredModel) -> RegisteredModel:
        if model.name not in self._models:
            self._models[model.name] = {}
        self._models[model.name][model.version] = model
        self._audit("register", model.name, model.version, f"Registered in {model.stage.value}")
        return model

    def approve_governance(self, name: str, version: str, reviewer: str) -> RegisteredModel:
        model = self._get(name, version)
        model.governance_status = GovernanceStatus.APPROVED
        model.audit_log.append(f"Governance approved by {reviewer}")
        self._audit("governance_approve", name, version, f"Approved by {reviewer}")
        return model

    def reject_governance(self, name: str, version: str, reviewer: str, reason: str) -> RegisteredModel:
        model = self._get(name, version)
        model.governance_status = GovernanceStatus.REJECTED
        model.audit_log.append(f"Governance rejected by {reviewer}: {reason}")
        self._audit("governance_reject", name, version, f"Rejected by {reviewer}: {reason}")
        return model

    def promote(self, name: str, version: str, target_stage: ModelStage,
                approver: str) -> RegisteredModel:
        """Promote a model to a target stage with governance gate."""
        model = self._get(name, version)

        if self.require_governance_approval and \
                model.governance_status != GovernanceStatus.APPROVED:
            raise PermissionError(
                f"Model '{name}' v{version} requires governance approval before promotion "
                f"(current: {model.governance_status.value})"
            )

        # Enforce valid stage transitions
        valid_transitions = {
            ModelStage.DEVELOPMENT: [ModelStage.STAGING],
            ModelStage.STAGING: [ModelStage.PRODUCTION, ModelStage.DEVELOPMENT],
            ModelStage.PRODUCTION: [ModelStage.ARCHIVED],
            ModelStage.ARCHIVED: [],
        }
        if target_stage not in valid_transitions.get(model.stage, []):
            raise ValueError(
                f"Invalid stage transition: {model.stage.value} -> {target_stage.value}. "
                f"Allowed: {[s.value for s in valid_transitions.get(model.stage, [])]}"
            )

        # Archive current production model if promoting to production
        if target_stage == ModelStage.PRODUCTION:
            for ver, m in self._models.get(name, {}).items():
                if m.stage == ModelStage.PRODUCTION and ver != version:
                    m.stage = ModelStage.ARCHIVED
                    m.audit_log.append(f"Auto-archived: replaced by v{version}")
                    self._audit("auto_archive", name, ver, f"Replaced by v{version}")

        old_stage = model.stage
        model.stage = target_stage
        model.audit_log.append(f"Promoted {old_stage.value} -> {target_stage.value} by {approver}")
        self._audit("promote", name, version, f"{old_stage.value} -> {target_stage.value} by {approver}")
        return model

    def get_lineage_report(self, name: str, version: str) -> dict:
        model = self._get(name, version)
        return {
            "model": name,
            "version": version,
            "stage": model.stage.value,
            "lineage": {
                "training_dataset": model.lineage.training_dataset,
                "feature_store_version": model.lineage.feature_store_version,
                "training_job_id": model.lineage.training_job_id,
                "code_commit_sha": model.lineage.code_commit_sha,
                "data_version": model.lineage.data_version,
            },
            "metrics": model.metrics,
            "governance": model.governance_status.value,
        }

    def _get(self, name: str, version: str) -> RegisteredModel:
        if name not in self._models or version not in self._models[name]:
            raise KeyError(f"Model '{name}' v{version} not found")
        return self._models[name][version]

    def _audit(self, action: str, name: str, version: str, detail: str) -> None:
        self._audit_trail.append({"action": action, "model": name, "version": version, "detail": detail})

    def list_models_by_stage(self, stage: ModelStage) -> list[RegisteredModel]:
        result = []
        for versions in self._models.values():
            for model in versions.values():
                if model.stage == stage:
                    result.append(model)
        return result

    @property
    def audit_trail(self) -> list[dict]:
        return list(self._audit_trail)


# ---------------------------------------------------------------------------
# TerraformPlanValidator — IaC drift detection, resource compliance
# ---------------------------------------------------------------------------

class ResourceType(Enum):
    S3_BUCKET = "aws_s3_bucket"
    IAM_ROLE = "aws_iam_role"
    IAM_POLICY = "aws_iam_policy"
    DATABRICKS_CLUSTER = "databricks_cluster"
    DATABRICKS_JOB = "databricks_job"
    LAMBDA_FUNCTION = "aws_lambda_function"
    EMR_CLUSTER = "aws_emr_cluster"


class ComplianceRule(Enum):
    S3_VERSIONING_REQUIRED = "S3_VERSIONING_REQUIRED"
    S3_ENCRYPTION_REQUIRED = "S3_ENCRYPTION_REQUIRED"
    IAM_NO_WILDCARD_ACTIONS = "IAM_NO_WILDCARD_ACTIONS"
    IAM_NO_WILDCARD_RESOURCES = "IAM_NO_WILDCARD_RESOURCES"
    DATABRICKS_AUTOSCALE_REQUIRED = "DATABRICKS_AUTOSCALE_REQUIRED"


@dataclass
class TerraformResource:
    resource_type: ResourceType
    resource_id: str
    config: dict[str, Any]
    planned_config: Optional[dict[str, Any]] = None  # What Terraform plans to apply


@dataclass
class DriftResult:
    resource_id: str
    has_drift: bool
    drifted_fields: list[dict]  # [{field, actual, planned}]


@dataclass
class ComplianceResult:
    resource_id: str
    passed_rules: list[str]
    failed_rules: list[str]
    compliant: bool


class TerraformPlanValidator:
    """
    Validates Terraform IaC plans for AI platform resources.
    Detects configuration drift, enforces compliance rules,
    and estimates cost impact of planned changes.
    """

    # Approximate hourly costs (USD) for cost estimation
    _COST_PER_HOUR = {
        ResourceType.EMR_CLUSTER: 2.50,
        ResourceType.DATABRICKS_CLUSTER: 1.80,
        ResourceType.LAMBDA_FUNCTION: 0.02,
        ResourceType.S3_BUCKET: 0.023,  # per GB/month approximated
        ResourceType.IAM_ROLE: 0.0,
        ResourceType.IAM_POLICY: 0.0,
    }

    def __init__(self):
        self._resources: dict[str, TerraformResource] = {}
        self._compliance_violations: list[dict] = []

    def register_resource(self, resource: TerraformResource) -> None:
        self._resources[resource.resource_id] = resource

    def detect_drift(self, resource_id: str) -> DriftResult:
        """Compare actual config vs planned config to detect drift."""
        if resource_id not in self._resources:
            raise KeyError(f"Resource '{resource_id}' not registered")

        resource = self._resources[resource_id]
        if not resource.planned_config:
            return DriftResult(resource_id=resource_id, has_drift=False, drifted_fields=[])

        drifted = []
        actual = resource.config
        planned = resource.planned_config

        all_keys = set(actual) | set(planned)
        for key in all_keys:
            act_val = actual.get(key)
            plan_val = planned.get(key)
            if act_val != plan_val:
                drifted.append({"field": key, "actual": act_val, "planned": plan_val})

        return DriftResult(resource_id=resource_id, has_drift=len(drifted) > 0, drifted_fields=drifted)

    def check_compliance(self, resource_id: str) -> ComplianceResult:
        """Check resource configuration against compliance rules."""
        if resource_id not in self._resources:
            raise KeyError(f"Resource '{resource_id}' not registered")

        resource = self._resources[resource_id]
        passed, failed = [], []

        if resource.resource_type == ResourceType.S3_BUCKET:
            if resource.config.get("versioning_enabled"):
                passed.append(ComplianceRule.S3_VERSIONING_REQUIRED.value)
            else:
                failed.append(ComplianceRule.S3_VERSIONING_REQUIRED.value)

            if resource.config.get("encryption") in ("AES256", "aws:kms"):
                passed.append(ComplianceRule.S3_ENCRYPTION_REQUIRED.value)
            else:
                failed.append(ComplianceRule.S3_ENCRYPTION_REQUIRED.value)

        elif resource.resource_type in (ResourceType.IAM_ROLE, ResourceType.IAM_POLICY):
            actions = resource.config.get("actions", [])
            resources_list = resource.config.get("resources", [])

            if "*" not in actions:
                passed.append(ComplianceRule.IAM_NO_WILDCARD_ACTIONS.value)
            else:
                failed.append(ComplianceRule.IAM_NO_WILDCARD_ACTIONS.value)

            if "*" not in resources_list:
                passed.append(ComplianceRule.IAM_NO_WILDCARD_RESOURCES.value)
            else:
                failed.append(ComplianceRule.IAM_NO_WILDCARD_RESOURCES.value)

        elif resource.resource_type == ResourceType.DATABRICKS_CLUSTER:
            if resource.config.get("autoscale_enabled"):
                passed.append(ComplianceRule.DATABRICKS_AUTOSCALE_REQUIRED.value)
            else:
                failed.append(ComplianceRule.DATABRICKS_AUTOSCALE_REQUIRED.value)

        result = ComplianceResult(
            resource_id=resource_id,
            passed_rules=passed,
            failed_rules=failed,
            compliant=len(failed) == 0
        )
        if failed:
            self._compliance_violations.append({"resource_id": resource_id, "violations": failed})
        return result

    def estimate_monthly_cost(self, resource_ids: Optional[list[str]] = None) -> dict:
        """Estimate monthly cost for registered (or specified) resources."""
        targets = resource_ids or list(self._resources.keys())
        breakdown = {}
        total = 0.0
        for rid in targets:
            if rid not in self._resources:
                continue
            r = self._resources[rid]
            hourly = self._COST_PER_HOUR.get(r.resource_type, 0.0)
            monthly = hourly * 24 * 30
            breakdown[rid] = {"resource_type": r.resource_type.value, "monthly_usd": round(monthly, 2)}
            total += monthly
        return {"total_monthly_usd": round(total, 2), "breakdown": breakdown}

    def non_compliant_resources(self) -> list[str]:
        return [v["resource_id"] for v in self._compliance_violations]

    @property
    def all_resources(self) -> list[TerraformResource]:
        return list(self._resources.values())


# ---------------------------------------------------------------------------
# AWSPlatformArchitect — IAM policy design, observability, security patterns
# ---------------------------------------------------------------------------

class IAMEffect(Enum):
    ALLOW = "Allow"
    DENY = "Deny"


@dataclass
class IAMStatement:
    effect: IAMEffect
    actions: list[str]
    resources: list[str]
    conditions: dict[str, Any] = field(default_factory=dict)
    principal: Optional[str] = None


@dataclass
class IAMPolicy:
    policy_id: str
    description: str
    statements: list[IAMStatement]
    attached_to: list[str] = field(default_factory=list)  # role/user ARNs

    def to_document(self) -> dict:
        return {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": s.effect.value,
                    "Action": s.actions,
                    "Resource": s.resources,
                    **({"Condition": s.conditions} if s.conditions else {}),
                    **({"Principal": s.principal} if s.principal else {}),
                }
                for s in self.statements
            ]
        }


@dataclass
class ObservabilityConfig:
    namespace: str
    metrics: list[str]
    alarm_thresholds: dict[str, float]  # metric -> threshold
    log_groups: list[str]
    dashboard_name: str


class AWSPlatformArchitect:
    """
    Designs AWS IAM policies, observability configurations,
    and security patterns for AI platform infrastructure.
    """

    def __init__(self):
        self._policies: dict[str, IAMPolicy] = {}
        self._observability_configs: dict[str, ObservabilityConfig] = {}
        self._security_findings: list[dict] = []

    def create_policy(self, policy: IAMPolicy) -> IAMPolicy:
        self._policies[policy.policy_id] = policy
        return policy

    def validate_policy(self, policy_id: str) -> dict:
        """Validate an IAM policy for security best practices."""
        if policy_id not in self._policies:
            raise KeyError(f"Policy '{policy_id}' not found")

        policy = self._policies[policy_id]
        findings = []

        for stmt in policy.statements:
            if stmt.effect == IAMEffect.ALLOW:
                if "*" in stmt.actions:
                    findings.append({
                        "severity": "HIGH",
                        "rule": "NO_WILDCARD_ACTIONS",
                        "detail": f"Wildcard action '*' in ALLOW statement"
                    })
                if "*" in stmt.resources:
                    findings.append({
                        "severity": "HIGH",
                        "rule": "NO_WILDCARD_RESOURCES",
                        "detail": f"Wildcard resource '*' in ALLOW statement"
                    })
                if any(a.endswith(":*") for a in stmt.actions):
                    findings.append({
                        "severity": "MEDIUM",
                        "rule": "SERVICE_WILDCARD_ACTION",
                        "detail": f"Service-level wildcard in actions"
                    })

        self._security_findings.extend(findings)
        return {
            "policy_id": policy_id,
            "findings": findings,
            "secure": len([f for f in findings if f["severity"] == "HIGH"]) == 0
        }

    def create_observability_config(self, config: ObservabilityConfig) -> ObservabilityConfig:
        self._observability_configs[config.namespace] = config
        return config

    def check_alarm_coverage(self, namespace: str) -> dict:
        """Check that all metrics have alarm thresholds configured."""
        if namespace not in self._observability_configs:
            raise KeyError(f"Namespace '{namespace}' not found")
        config = self._observability_configs[namespace]
        covered = [m for m in config.metrics if m in config.alarm_thresholds]
        uncovered = [m for m in config.metrics if m not in config.alarm_thresholds]
        return {
            "namespace": namespace,
            "total_metrics": len(config.metrics),
            "covered": len(covered),
            "uncovered": uncovered,
            "coverage_pct": round(len(covered) / len(config.metrics) * 100, 1) if config.metrics else 0.0
        }

    def generate_least_privilege_policy(self, service: str, actions: list[str],
                                         resource_arns: list[str]) -> IAMPolicy:
        """Generate a least-privilege IAM policy for a service."""
        policy_id = f"lp_{service}_{len(self._policies)}"
        stmt = IAMStatement(
            effect=IAMEffect.ALLOW,
            actions=actions,
            resources=resource_arns,
        )
        policy = IAMPolicy(
            policy_id=policy_id,
            description=f"Least-privilege policy for {service}",
            statements=[stmt]
        )
        self._policies[policy_id] = policy
        return policy

    def get_high_severity_findings(self) -> list[dict]:
        return [f for f in self._security_findings if f["severity"] == "HIGH"]

    @property
    def policy_count(self) -> int:
        return len(self._policies)


# ---------------------------------------------------------------------------
# LakehouseArchitectureDesigner — Medallion layers, data contracts, governance
# ---------------------------------------------------------------------------

class MedallionLayer(Enum):
    BRONZE = "bronze"   # raw ingestion
    SILVER = "silver"   # cleaned/conformed
    GOLD = "gold"       # aggregated/business-ready


class DataQualityRule(Enum):
    NOT_NULL = "NOT_NULL"
    UNIQUE = "UNIQUE"
    RANGE_CHECK = "RANGE_CHECK"
    REGEX_MATCH = "REGEX_MATCH"
    REFERENTIAL_INTEGRITY = "REFERENTIAL_INTEGRITY"


@dataclass
class DataContract:
    contract_id: str
    source_table: str
    target_table: str
    layer: MedallionLayer
    quality_rules: list[dict]  # [{rule, column, params}]
    sla_hours: float = 24.0
    owner: str = ""


@dataclass
class DataContractValidation:
    contract_id: str
    passed_rules: list[str]
    failed_rules: list[str]
    sla_met: bool
    compliant: bool


class LakehouseArchitectureDesigner:
    """
    Designs and validates Lakehouse architecture patterns:
    medallion layer definitions, data contracts, quality rules,
    and governance policy enforcement across Bronze/Silver/Gold.
    """

    def __init__(self):
        self._tables: dict[str, dict] = {}   # fqn -> {layer, schema, contract_id}
        self._contracts: dict[str, DataContract] = {}
        self._layer_counts: dict[MedallionLayer, int] = {l: 0 for l in MedallionLayer}

    def register_table(self, fqn: str, layer: MedallionLayer,
                        schema: dict[str, str], contract_id: Optional[str] = None) -> None:
        self._tables[fqn] = {"layer": layer, "schema": schema, "contract_id": contract_id}
        self._layer_counts[layer] += 1

    def register_contract(self, contract: DataContract) -> DataContract:
        self._contracts[contract.contract_id] = contract
        return contract

    def validate_contract(self, contract_id: str,
                           actual_hours_elapsed: float = 0.0) -> DataContractValidation:
        """Validate a data contract's quality rules and SLA."""
        if contract_id not in self._contracts:
            raise KeyError(f"Contract '{contract_id}' not found")

        contract = self._contracts[contract_id]
        passed, failed = [], []

        for rule_def in contract.quality_rules:
            rule = rule_def.get("rule")
            column = rule_def.get("column", "")
            params = rule_def.get("params", {})

            if rule == DataQualityRule.NOT_NULL.value:
                null_count = params.get("null_count", 0)
                if null_count == 0:
                    passed.append(f"{rule}:{column}")
                else:
                    failed.append(f"{rule}:{column} (null_count={null_count})")

            elif rule == DataQualityRule.UNIQUE.value:
                duplicate_count = params.get("duplicate_count", 0)
                if duplicate_count == 0:
                    passed.append(f"{rule}:{column}")
                else:
                    failed.append(f"{rule}:{column} (duplicates={duplicate_count})")

            elif rule == DataQualityRule.RANGE_CHECK.value:
                min_val = params.get("min")
                max_val = params.get("max")
                out_of_range = params.get("out_of_range_count", 0)
                if out_of_range == 0:
                    passed.append(f"{rule}:{column}[{min_val},{max_val}]")
                else:
                    failed.append(f"{rule}:{column} ({out_of_range} out of range)")

            elif rule == DataQualityRule.REFERENTIAL_INTEGRITY.value:
                orphan_count = params.get("orphan_count", 0)
                if orphan_count == 0:
                    passed.append(f"{rule}:{column}")
                else:
                    failed.append(f"{rule}:{column} ({orphan_count} orphans)")

        sla_met = actual_hours_elapsed <= contract.sla_hours

        return DataContractValidation(
            contract_id=contract_id,
            passed_rules=passed,
            failed_rules=failed,
            sla_met=sla_met,
            compliant=len(failed) == 0 and sla_met
        )

    def get_layer_summary(self) -> dict[str, int]:
        return {layer.value: count for layer, count in self._layer_counts.items()}

    def get_tables_by_layer(self, layer: MedallionLayer) -> list[str]:
        return [fqn for fqn, info in self._tables.items() if info["layer"] == layer]

    def validate_medallion_progression(self, bronze_fqn: str,
                                        silver_fqn: str, gold_fqn: str) -> dict:
        """
        Validate that a Bronze→Silver→Gold table chain is correctly registered
        with appropriate layers.
        """
        issues = []
        for fqn, expected_layer in [(bronze_fqn, MedallionLayer.BRONZE),
                                     (silver_fqn, MedallionLayer.SILVER),
                                     (gold_fqn, MedallionLayer.GOLD)]:
            if fqn not in self._tables:
                issues.append(f"Table '{fqn}' not registered")
            elif self._tables[fqn]["layer"] != expected_layer:
                actual = self._tables[fqn]["layer"].value
                issues.append(f"'{fqn}' registered as {actual}, expected {expected_layer.value}")

        return {"valid": len(issues) == 0, "issues": issues,
                "chain": [bronze_fqn, silver_fqn, gold_fqn]}
