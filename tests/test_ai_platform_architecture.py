"""
Tests for Hays AI Platform Architecture POC
Covers: DatabricksPlatformDesigner, MLflowPlatformRegistry, TerraformPlanValidator,
        AWSPlatformArchitect, LakehouseArchitectureDesigner
"""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ai_platform_architecture import (
    DatabricksPlatformDesigner, CatalogTable, ClusterConfig, CatalogPrivilege,
    DeltaChangeType,
    MLflowPlatformRegistry, RegisteredModel, ModelStage, ModelLineage,
    GovernanceStatus,
    TerraformPlanValidator, TerraformResource, ResourceType, ComplianceRule,
    AWSPlatformArchitect, IAMPolicy, IAMStatement, IAMEffect, ObservabilityConfig,
    LakehouseArchitectureDesigner, DataContract, MedallionLayer, DataQualityRule,
)


# ---------------------------------------------------------------------------
# DatabricksPlatformDesigner Tests
# ---------------------------------------------------------------------------

class TestDatabricksPlatformDesigner:

    def test_register_and_retrieve_catalog(self):
        d = DatabricksPlatformDesigner()
        d.register_catalog("ml_catalog", owner="data_team")
        assert "ml_catalog" in d._catalogs
        assert d._catalogs["ml_catalog"]["owner"] == "data_team"

    def test_register_table(self):
        d = DatabricksPlatformDesigner()
        table = CatalogTable("ml_catalog", "features", "user_features",
                             {"user_id": "STRING", "spend": "DOUBLE"})
        d.register_table(table)
        assert d._catalogs["ml_catalog"]["schemas"]["features"]["user_features"] is table

    def test_grant_privilege_recorded(self):
        d = DatabricksPlatformDesigner()
        g = d.grant_privilege("data_scientist", "ml_catalog", "features", "user_features",
                              CatalogPrivilege.READ)
        assert g["principal"] == "data_scientist"
        assert g["privilege"] == "READ"
        assert g["scope"] == "table"

    def test_grant_catalog_scope(self):
        d = DatabricksPlatformDesigner()
        g = d.grant_privilege("admin", "ml_catalog", None, None, CatalogPrivilege.ALL_PRIVILEGES)
        assert g["scope"] == "catalog"

    def test_get_access_grants_filtered(self):
        d = DatabricksPlatformDesigner()
        d.grant_privilege("alice", "cat", "sch", "tbl", CatalogPrivilege.READ)
        d.grant_privilege("bob", "cat", "sch", "tbl", CatalogPrivilege.WRITE)
        alice_grants = d.get_access_grants("alice")
        assert len(alice_grants) == 1
        assert alice_grants[0]["principal"] == "alice"

    def test_schema_evolution_column_added_non_breaking(self):
        d = DatabricksPlatformDesigner()
        result = d.validate_schema_evolution(
            "catalog.schema.tbl",
            {"id": "STRING", "val": "DOUBLE"},
            {"id": "STRING", "val": "DOUBLE", "new_col": "INT"}
        )
        assert result.compatible is True
        assert any(c["type"] == DeltaChangeType.ADD_COLUMN.value for c in result.changes)

    def test_schema_evolution_column_dropped_breaking(self):
        d = DatabricksPlatformDesigner()
        result = d.validate_schema_evolution(
            "cat.sch.tbl",
            {"id": "STRING", "amount": "DOUBLE"},
            {"id": "STRING"}
        )
        assert result.compatible is False
        assert any(c["type"] == DeltaChangeType.DROP_COLUMN.value for c in result.breaking_changes)

    def test_schema_evolution_type_change_widening_ok(self):
        d = DatabricksPlatformDesigner()
        result = d.validate_schema_evolution(
            "cat.sch.tbl", {"count": "INT"}, {"count": "LONG"}
        )
        assert result.compatible is True

    def test_schema_evolution_type_change_narrowing_breaking(self):
        d = DatabricksPlatformDesigner()
        result = d.validate_schema_evolution(
            "cat.sch.tbl", {"amount": "DOUBLE"}, {"amount": "INT"}
        )
        assert result.compatible is False

    def test_validate_cluster_config_valid(self):
        d = DatabricksPlatformDesigner()
        c = ClusterConfig("c1", "i3.xlarge", 2, 10, autoscale_enabled=True)
        d.register_cluster(c)
        result = d.validate_cluster_config("c1")
        assert result["valid"] is True
        assert result["issues"] == []

    def test_validate_cluster_config_max_less_than_min(self):
        d = DatabricksPlatformDesigner()
        c = ClusterConfig("c2", "i3.xlarge", 5, 3, autoscale_enabled=True)
        d.register_cluster(c)
        result = d.validate_cluster_config("c2")
        assert result["valid"] is False
        assert any("max_workers" in i for i in result["issues"])

    def test_validate_cluster_unknown_raises(self):
        d = DatabricksPlatformDesigner()
        with pytest.raises(KeyError):
            d.validate_cluster_config("nonexistent")

    def test_evolution_log_populated(self):
        d = DatabricksPlatformDesigner()
        d.validate_schema_evolution("t", {"a": "INT"}, {"a": "INT", "b": "STRING"})
        assert len(d.evolution_log) == 1


# ---------------------------------------------------------------------------
# MLflowPlatformRegistry Tests
# ---------------------------------------------------------------------------

class TestMLflowPlatformRegistry:

    def _make_model(self, name="risk_model", version="1.0",
                    stage=ModelStage.DEVELOPMENT) -> RegisteredModel:
        lineage = ModelLineage(
            training_dataset="s3://ml-data/train_v3",
            feature_store_version="v12",
            training_job_id="job_2026_001",
            code_commit_sha="abc123def",
            data_version="2026-03-25"
        )
        return RegisteredModel(name=name, version=version, stage=stage,
                               lineage=lineage, metrics={"accuracy": 0.91})

    def test_register_model(self):
        reg = MLflowPlatformRegistry()
        model = self._make_model()
        reg.register_model(model)
        assert reg._models["risk_model"]["1.0"] is model

    def test_approve_governance(self):
        reg = MLflowPlatformRegistry()
        model = self._make_model()
        reg.register_model(model)
        reg.approve_governance("risk_model", "1.0", "mlops_lead")
        assert model.governance_status == GovernanceStatus.APPROVED

    def test_reject_governance(self):
        reg = MLflowPlatformRegistry()
        model = self._make_model()
        reg.register_model(model)
        reg.reject_governance("risk_model", "1.0", "reviewer", "Accuracy too low")
        assert model.governance_status == GovernanceStatus.REJECTED

    def test_promote_dev_to_staging(self):
        reg = MLflowPlatformRegistry()
        model = self._make_model()
        reg.register_model(model)
        reg.approve_governance("risk_model", "1.0", "lead")
        reg.promote("risk_model", "1.0", ModelStage.STAGING, "lead")
        assert model.stage == ModelStage.STAGING

    def test_promote_without_approval_raises(self):
        reg = MLflowPlatformRegistry(require_governance_approval=True)
        model = self._make_model()
        reg.register_model(model)
        with pytest.raises(PermissionError, match="governance approval"):
            reg.promote("risk_model", "1.0", ModelStage.STAGING, "lead")

    def test_promote_invalid_transition_raises(self):
        reg = MLflowPlatformRegistry()
        model = self._make_model(stage=ModelStage.PRODUCTION)
        reg.register_model(model)
        reg.approve_governance("risk_model", "1.0", "lead")
        with pytest.raises(ValueError, match="Invalid stage transition"):
            reg.promote("risk_model", "1.0", ModelStage.STAGING, "lead")

    def test_promote_to_production_archives_old(self):
        reg = MLflowPlatformRegistry()
        m1 = self._make_model(version="1.0", stage=ModelStage.STAGING)
        m2 = self._make_model(version="2.0", stage=ModelStage.STAGING)
        reg.register_model(m1)
        reg.register_model(m2)
        reg.approve_governance("risk_model", "1.0", "lead")
        reg.approve_governance("risk_model", "2.0", "lead")
        reg.promote("risk_model", "1.0", ModelStage.PRODUCTION, "lead")
        reg.promote("risk_model", "2.0", ModelStage.PRODUCTION, "lead")
        assert m1.stage == ModelStage.ARCHIVED
        assert m2.stage == ModelStage.PRODUCTION

    def test_lineage_report(self):
        reg = MLflowPlatformRegistry()
        model = self._make_model()
        reg.register_model(model)
        report = reg.get_lineage_report("risk_model", "1.0")
        assert report["lineage"]["training_dataset"] == "s3://ml-data/train_v3"
        assert report["lineage"]["code_commit_sha"] == "abc123def"

    def test_list_models_by_stage(self):
        reg = MLflowPlatformRegistry()
        m1 = self._make_model("m1", stage=ModelStage.STAGING)
        m2 = self._make_model("m2", stage=ModelStage.DEVELOPMENT)
        reg.register_model(m1)
        reg.register_model(m2)
        staging = reg.list_models_by_stage(ModelStage.STAGING)
        assert len(staging) == 1 and staging[0].name == "m1"

    def test_audit_trail_populated(self):
        reg = MLflowPlatformRegistry()
        model = self._make_model()
        reg.register_model(model)
        reg.approve_governance("risk_model", "1.0", "lead")
        assert len(reg.audit_trail) >= 2

    def test_get_unknown_model_raises(self):
        reg = MLflowPlatformRegistry()
        with pytest.raises(KeyError):
            reg.get_lineage_report("ghost", "1.0")


# ---------------------------------------------------------------------------
# TerraformPlanValidator Tests
# ---------------------------------------------------------------------------

class TestTerraformPlanValidator:

    def test_no_drift_when_configs_match(self):
        v = TerraformPlanValidator()
        r = TerraformResource(ResourceType.S3_BUCKET, "bucket-prod",
                              config={"versioning_enabled": True, "encryption": "AES256"},
                              planned_config={"versioning_enabled": True, "encryption": "AES256"})
        v.register_resource(r)
        result = v.detect_drift("bucket-prod")
        assert result.has_drift is False

    def test_drift_detected_on_config_mismatch(self):
        v = TerraformPlanValidator()
        r = TerraformResource(ResourceType.S3_BUCKET, "bucket-dev",
                              config={"versioning_enabled": False},
                              planned_config={"versioning_enabled": True})
        v.register_resource(r)
        result = v.detect_drift("bucket-dev")
        assert result.has_drift is True
        assert result.drifted_fields[0]["field"] == "versioning_enabled"

    def test_drift_unknown_resource_raises(self):
        v = TerraformPlanValidator()
        with pytest.raises(KeyError):
            v.detect_drift("unknown")

    def test_s3_compliance_pass(self):
        v = TerraformPlanValidator()
        r = TerraformResource(ResourceType.S3_BUCKET, "b1",
                              config={"versioning_enabled": True, "encryption": "aws:kms"})
        v.register_resource(r)
        result = v.check_compliance("b1")
        assert result.compliant is True
        assert ComplianceRule.S3_VERSIONING_REQUIRED.value in result.passed_rules
        assert ComplianceRule.S3_ENCRYPTION_REQUIRED.value in result.passed_rules

    def test_s3_compliance_fail_no_encryption(self):
        v = TerraformPlanValidator()
        r = TerraformResource(ResourceType.S3_BUCKET, "b2",
                              config={"versioning_enabled": True, "encryption": None})
        v.register_resource(r)
        result = v.check_compliance("b2")
        assert result.compliant is False
        assert ComplianceRule.S3_ENCRYPTION_REQUIRED.value in result.failed_rules

    def test_iam_wildcard_action_fails(self):
        v = TerraformPlanValidator()
        r = TerraformResource(ResourceType.IAM_POLICY, "bad-policy",
                              config={"actions": ["*"], "resources": ["arn:aws:s3:::bucket/*"]})
        v.register_resource(r)
        result = v.check_compliance("bad-policy")
        assert ComplianceRule.IAM_NO_WILDCARD_ACTIONS.value in result.failed_rules

    def test_iam_compliant_least_privilege(self):
        v = TerraformPlanValidator()
        r = TerraformResource(ResourceType.IAM_POLICY, "lp-policy",
                              config={"actions": ["s3:GetObject", "s3:PutObject"],
                                      "resources": ["arn:aws:s3:::ml-bucket/*"]})
        v.register_resource(r)
        result = v.check_compliance("lp-policy")
        assert ComplianceRule.IAM_NO_WILDCARD_ACTIONS.value in result.passed_rules
        assert ComplianceRule.IAM_NO_WILDCARD_RESOURCES.value in result.passed_rules

    def test_databricks_autoscale_required(self):
        v = TerraformPlanValidator()
        r = TerraformResource(ResourceType.DATABRICKS_CLUSTER, "c1",
                              config={"autoscale_enabled": False})
        v.register_resource(r)
        result = v.check_compliance("c1")
        assert ComplianceRule.DATABRICKS_AUTOSCALE_REQUIRED.value in result.failed_rules

    def test_cost_estimation(self):
        v = TerraformPlanValidator()
        v.register_resource(TerraformResource(ResourceType.EMR_CLUSTER, "emr1", config={}))
        v.register_resource(TerraformResource(ResourceType.IAM_ROLE, "role1", config={}))
        estimate = v.estimate_monthly_cost()
        assert estimate["total_monthly_usd"] > 0
        assert "emr1" in estimate["breakdown"]

    def test_non_compliant_resources_list(self):
        v = TerraformPlanValidator()
        v.register_resource(TerraformResource(ResourceType.S3_BUCKET, "bad",
                                              config={"versioning_enabled": False, "encryption": None}))
        v.check_compliance("bad")
        assert "bad" in v.non_compliant_resources()


# ---------------------------------------------------------------------------
# AWSPlatformArchitect Tests
# ---------------------------------------------------------------------------

class TestAWSPlatformArchitect:

    def test_create_and_retrieve_policy(self):
        arch = AWSPlatformArchitect()
        stmt = IAMStatement(IAMEffect.ALLOW, ["s3:GetObject"], ["arn:aws:s3:::ml/*"])
        policy = IAMPolicy("pol1", "ML read policy", [stmt])
        arch.create_policy(policy)
        assert arch.policy_count == 1

    def test_validate_policy_no_issues(self):
        arch = AWSPlatformArchitect()
        stmt = IAMStatement(IAMEffect.ALLOW, ["s3:GetObject", "s3:PutObject"],
                            ["arn:aws:s3:::ml-bucket/*"])
        policy = IAMPolicy("safe_pol", "Safe policy", [stmt])
        arch.create_policy(policy)
        result = arch.validate_policy("safe_pol")
        assert result["secure"] is True
        assert result["findings"] == []

    def test_validate_policy_wildcard_action_high_severity(self):
        arch = AWSPlatformArchitect()
        stmt = IAMStatement(IAMEffect.ALLOW, ["*"], ["arn:aws:s3:::*"])
        policy = IAMPolicy("bad_pol", "Bad policy", [stmt])
        arch.create_policy(policy)
        result = arch.validate_policy("bad_pol")
        assert result["secure"] is False
        high = [f for f in result["findings"] if f["severity"] == "HIGH"]
        assert len(high) > 0

    def test_validate_policy_service_wildcard_medium(self):
        arch = AWSPlatformArchitect()
        stmt = IAMStatement(IAMEffect.ALLOW, ["s3:*"], ["arn:aws:s3:::ml-bucket"])
        policy = IAMPolicy("medium_pol", "Medium risk", [stmt])
        arch.create_policy(policy)
        result = arch.validate_policy("medium_pol")
        medium = [f for f in result["findings"] if f["severity"] == "MEDIUM"]
        assert len(medium) > 0

    def test_validate_unknown_policy_raises(self):
        arch = AWSPlatformArchitect()
        with pytest.raises(KeyError):
            arch.validate_policy("nonexistent")

    def test_observability_alarm_coverage_full(self):
        arch = AWSPlatformArchitect()
        config = ObservabilityConfig(
            namespace="MLPlatform",
            metrics=["model_latency_p99", "error_rate", "throughput"],
            alarm_thresholds={"model_latency_p99": 500.0, "error_rate": 0.05, "throughput": 100.0},
            log_groups=["/ml/platform"],
            dashboard_name="MLPlatformDashboard"
        )
        arch.create_observability_config(config)
        result = arch.check_alarm_coverage("MLPlatform")
        assert result["coverage_pct"] == 100.0
        assert result["uncovered"] == []

    def test_observability_alarm_coverage_partial(self):
        arch = AWSPlatformArchitect()
        config = ObservabilityConfig(
            namespace="Partial",
            metrics=["latency", "errors", "cpu"],
            alarm_thresholds={"latency": 200.0},
            log_groups=[],
            dashboard_name="Partial"
        )
        arch.create_observability_config(config)
        result = arch.check_alarm_coverage("Partial")
        assert "errors" in result["uncovered"]
        assert "cpu" in result["uncovered"]

    def test_generate_least_privilege_policy(self):
        arch = AWSPlatformArchitect()
        policy = arch.generate_least_privilege_policy(
            "databricks", ["s3:GetObject", "s3:ListBucket"],
            ["arn:aws:s3:::ml-data/*"]
        )
        assert policy.statements[0].effect == IAMEffect.ALLOW
        assert "s3:GetObject" in policy.statements[0].actions

    def test_get_high_severity_findings(self):
        arch = AWSPlatformArchitect()
        stmt = IAMStatement(IAMEffect.ALLOW, ["*"], ["*"])
        policy = IAMPolicy("risky", "Risky", [stmt])
        arch.create_policy(policy)
        arch.validate_policy("risky")
        findings = arch.get_high_severity_findings()
        assert len(findings) >= 1


# ---------------------------------------------------------------------------
# LakehouseArchitectureDesigner Tests
# ---------------------------------------------------------------------------

class TestLakehouseArchitectureDesigner:

    def test_register_table_and_layer_count(self):
        lh = LakehouseArchitectureDesigner()
        lh.register_table("bronze.raw.events", MedallionLayer.BRONZE, {"id": "STRING"})
        lh.register_table("silver.clean.events", MedallionLayer.SILVER, {"id": "STRING"})
        summary = lh.get_layer_summary()
        assert summary["bronze"] == 1
        assert summary["silver"] == 1

    def test_get_tables_by_layer(self):
        lh = LakehouseArchitectureDesigner()
        lh.register_table("gold.agg.daily", MedallionLayer.GOLD, {"date": "DATE"})
        lh.register_table("bronze.raw.clicks", MedallionLayer.BRONZE, {"ts": "TIMESTAMP"})
        gold_tables = lh.get_tables_by_layer(MedallionLayer.GOLD)
        assert "gold.agg.daily" in gold_tables
        assert "bronze.raw.clicks" not in gold_tables

    def test_validate_contract_all_pass(self):
        lh = LakehouseArchitectureDesigner()
        contract = DataContract(
            contract_id="c1",
            source_table="bronze.raw.events",
            target_table="silver.clean.events",
            layer=MedallionLayer.SILVER,
            quality_rules=[
                {"rule": DataQualityRule.NOT_NULL.value, "column": "id", "params": {"null_count": 0}},
                {"rule": DataQualityRule.UNIQUE.value, "column": "id", "params": {"duplicate_count": 0}},
            ]
        )
        lh.register_contract(contract)
        result = lh.validate_contract("c1", actual_hours_elapsed=10.0)
        assert result.compliant is True
        assert len(result.failed_rules) == 0

    def test_validate_contract_null_violation(self):
        lh = LakehouseArchitectureDesigner()
        contract = DataContract(
            contract_id="c2",
            source_table="bronze.raw.orders",
            target_table="silver.clean.orders",
            layer=MedallionLayer.SILVER,
            quality_rules=[
                {"rule": DataQualityRule.NOT_NULL.value, "column": "order_id", "params": {"null_count": 42}},
            ]
        )
        lh.register_contract(contract)
        result = lh.validate_contract("c2")
        assert result.compliant is False
        assert any("order_id" in r for r in result.failed_rules)

    def test_validate_contract_sla_breach(self):
        lh = LakehouseArchitectureDesigner()
        contract = DataContract("c3", "src", "tgt", MedallionLayer.GOLD,
                                quality_rules=[], sla_hours=12.0)
        lh.register_contract(contract)
        result = lh.validate_contract("c3", actual_hours_elapsed=20.0)
        assert result.sla_met is False
        assert result.compliant is False

    def test_validate_contract_range_check(self):
        lh = LakehouseArchitectureDesigner()
        contract = DataContract(
            contract_id="c4", source_table="src", target_table="tgt",
            layer=MedallionLayer.SILVER,
            quality_rules=[
                {"rule": DataQualityRule.RANGE_CHECK.value, "column": "age",
                 "params": {"min": 0, "max": 120, "out_of_range_count": 5}}
            ]
        )
        lh.register_contract(contract)
        result = lh.validate_contract("c4")
        assert any("age" in r for r in result.failed_rules)

    def test_validate_contract_referential_integrity(self):
        lh = LakehouseArchitectureDesigner()
        contract = DataContract(
            contract_id="c5", source_table="src", target_table="tgt",
            layer=MedallionLayer.GOLD,
            quality_rules=[
                {"rule": DataQualityRule.REFERENTIAL_INTEGRITY.value, "column": "customer_id",
                 "params": {"orphan_count": 0}}
            ]
        )
        lh.register_contract(contract)
        result = lh.validate_contract("c5")
        assert any("customer_id" in r for r in result.passed_rules)

    def test_medallion_progression_valid(self):
        lh = LakehouseArchitectureDesigner()
        lh.register_table("bronze.raw.events", MedallionLayer.BRONZE, {})
        lh.register_table("silver.clean.events", MedallionLayer.SILVER, {})
        lh.register_table("gold.agg.events", MedallionLayer.GOLD, {})
        result = lh.validate_medallion_progression(
            "bronze.raw.events", "silver.clean.events", "gold.agg.events")
        assert result["valid"] is True

    def test_medallion_progression_missing_table(self):
        lh = LakehouseArchitectureDesigner()
        lh.register_table("bronze.raw.x", MedallionLayer.BRONZE, {})
        result = lh.validate_medallion_progression(
            "bronze.raw.x", "silver.clean.x", "gold.agg.x")
        assert result["valid"] is False
        assert any("silver.clean.x" in i for i in result["issues"])

    def test_medallion_wrong_layer_detected(self):
        lh = LakehouseArchitectureDesigner()
        lh.register_table("bronze.raw.y", MedallionLayer.BRONZE, {})
        lh.register_table("silver.clean.y", MedallionLayer.GOLD, {})  # Wrong layer
        lh.register_table("gold.agg.y", MedallionLayer.GOLD, {})
        result = lh.validate_medallion_progression(
            "bronze.raw.y", "silver.clean.y", "gold.agg.y")
        assert result["valid"] is False

    def test_unknown_contract_raises(self):
        lh = LakehouseArchitectureDesigner()
        with pytest.raises(KeyError):
            lh.validate_contract("nonexistent")
