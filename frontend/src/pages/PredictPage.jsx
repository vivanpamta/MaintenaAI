import { useEffect, useMemo, useRef, useState } from "react";
import { Activity, AlertCircle, RotateCcw } from "lucide-react";
import {
  getMachines,
  getReferenceMetadata,
  submitPrediction,
} from "../api/prediction";
import { PredictionResultCard } from "../components/prediction/PredictionResultCard";
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  FormField,
  Input,
  PageContainer,
  PageHeader,
  Select,
  StatusBadge,
} from "../components/ui";

const INITIAL_FORM = {
  machine_id: "",
  machine_type: "",
  air_temperature: "",
  process_temperature: "",
  rotational_speed: "",
  torque: "",
  tool_wear: "",
};

const FALLBACK_TYPES = [
  { code: "L", label: "Low" },
  { code: "M", label: "Medium" },
  { code: "H", label: "High" },
];

const FALLBACK_SPECS = {
  machine_type: { name: "Machine Type", unit: null, hint: "Quality variant: L, M, or H." },
  air_temperature: { name: "Air temperature", unit: "K", hint: "Must be greater than 0." },
  process_temperature: { name: "Process temperature", unit: "K", hint: "Must be greater than 0." },
  rotational_speed: { name: "Rotational speed", unit: "rpm", hint: "Must be greater than 0." },
  torque: { name: "Torque", unit: "Nm", hint: "Must be 0 or greater." },
  tool_wear: { name: "Tool wear", unit: "min", hint: "Must be 0 or greater." },
};

const NUMERIC_RULES = [
  { key: "air_temperature", label: "Air temperature", allowZero: false },
  { key: "process_temperature", label: "Process temperature", allowZero: false },
  { key: "rotational_speed", label: "Rotational speed", allowZero: false },
  { key: "torque", label: "Torque", allowZero: true },
  { key: "tool_wear", label: "Tool wear", allowZero: true },
];

function validateFormValues(form) {
  const errors = {};

  if (!["L", "M", "H"].includes(form.machine_type)) {
    errors.machine_type = "Select a valid machine type (L, M, or H).";
  }

  for (const rule of NUMERIC_RULES) {
    const raw = String(form[rule.key] ?? "").trim();
    if (!raw) {
      errors[rule.key] = `${rule.label} is required.`;
      continue;
    }
    const num = Number(raw);
    if (!Number.isFinite(num)) {
      errors[rule.key] = `${rule.label} must be a valid finite number.`;
      continue;
    }
    if (rule.allowZero ? num < 0 : num <= 0) {
      errors[rule.key] = rule.allowZero
        ? `${rule.label} must be 0 or greater.`
        : `${rule.label} must be greater than 0.`;
    }
  }

  return errors;
}

export function PredictPage() {
  const [form, setForm] = useState(INITIAL_FORM);
  const [fieldErrors, setFieldErrors] = useState({});
  const [machines, setMachines] = useState([]);
  const [machinesLoading, setMachinesLoading] = useState(true);
  const [metadataLoadNotice, setMetadataLoadNotice] = useState(null);
  const [referenceMeta, setReferenceMeta] = useState(null);

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState(null);
  const [result, setResult] = useState(null);

  const submitAbortRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();

    async function loadInitialReference() {
      setMachinesLoading(true);
      setMetadataLoadNotice(null);

      const [machinesRes, refRes] = await Promise.allSettled([
        getMachines({ signal: controller.signal }),
        getReferenceMetadata({ signal: controller.signal }),
      ]);

      if (controller.signal.aborted) return;

      if (machinesRes.status === "fulfilled") {
        setMachines(machinesRes.value?.items || []);
      } else if (machinesRes.reason?.name !== "AbortError") {
        setMetadataLoadNotice(
          "Could not load registered machines; ad-hoc predictions remain available."
        );
      }

      if (refRes.status === "fulfilled") {
        setReferenceMeta(refRes.value);
      } else if (refRes.reason?.name !== "AbortError" && machinesRes.status === "fulfilled") {
        setMetadataLoadNotice("Could not load model reference metadata from backend.");
      }

      setMachinesLoading(false);
    }

    loadInitialReference();
    return () => {
      controller.abort();
      submitAbortRef.current?.abort();
    };
  }, []);

  const machinesById = useMemo(() => {
    const map = new Map();
    for (const item of machines) {
      map.set(item.id, item);
    }
    return map;
  }, [machines]);

  const featureSpecs = useMemo(() => {
    const merged = { ...FALLBACK_SPECS };
    for (const spec of referenceMeta?.sensor_features || []) {
      merged[spec.field_key] = {
        name: spec.name,
        unit: spec.unit,
        hint: spec.description,
      };
    }
    return merged;
  }, [referenceMeta]);

  const machineTypes = referenceMeta?.supported_machine_types || FALLBACK_TYPES;

  const handleFieldChange = (field, value) => {
    setForm((prev) => ({ ...prev, [field]: value }));
    if (fieldErrors[field]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[field];
        return next;
      });
    }
    if (submitError) {
      setSubmitError(null);
    }
  };

  const handleMachineSelect = (machineIdValue) => {
    if (!machineIdValue) {
      handleFieldChange("machine_id", "");
      return;
    }
    const selected = machinesById.get(Number(machineIdValue));
    setForm((prev) => ({
      ...prev,
      machine_id: machineIdValue,
      machine_type: selected ? selected.machine_type : prev.machine_type,
    }));
    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next.machine_type;
      return next;
    });
    if (submitError) {
      setSubmitError(null);
    }
  };

  const handleReset = () => {
    if (submitting) return;
    setForm(INITIAL_FORM);
    setFieldErrors({});
    setSubmitError(null);
    setResult(null);
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    if (submitting) return;

    const errors = validateFormValues(form);
    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors);
      return;
    }

    const payload = {
      machine_id: form.machine_id ? Number(form.machine_id) : null,
      machine_type: form.machine_type,
      air_temperature: Number(form.air_temperature),
      process_temperature: Number(form.process_temperature),
      rotational_speed: Number(form.rotational_speed),
      torque: Number(form.torque),
      tool_wear: Number(form.tool_wear),
    };

    submitAbortRef.current?.abort();
    const controller = new AbortController();
    submitAbortRef.current = controller;

    setSubmitting(true);
    setSubmitError(null);

    try {
      const response = await submitPrediction(payload, { signal: controller.signal });
      setResult(response);
    } catch (err) {
      if (err.name === "AbortError") return;
      // Preserve last successful result when a later submission fails
      setSubmitError(err.message || "Prediction request failed.");
    } finally {
      if (!controller.signal.aborted) {
        setSubmitting(false);
      }
    }
  };

  return (
    <PageContainer>
      <PageHeader
        title="New Prediction"
        description="Submit machine operating sensor readings to estimate failure probability and persist the result."
        badge={
          referenceMeta ? (
            <StatusBadge variant="info">{referenceMeta.model_name}</StatusBadge>
          ) : (
            <StatusBadge variant="neutral">Live Inference</StatusBadge>
          )
        }
      />

      {metadataLoadNotice && (
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs sm:text-sm text-amber-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-amber-600" aria-hidden="true" />
          <span>{metadataLoadNotice}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <Card className="lg:col-span-7">
          <CardHeader>
            <div>
              <CardTitle>Sensor Input Form</CardTitle>
              <CardDescription>
                All six UCI AI4I input features are required; registered machine selection is optional.
              </CardDescription>
            </div>
            <StatusBadge variant="info">6 Features</StatusBadge>
          </CardHeader>

          <CardContent>
            <form onSubmit={handleSubmit} noValidate className="space-y-5">
              <FormField
                label="Registered Machine (Optional)"
                htmlFor="predict-machine-id"
                hint={
                  machinesLoading
                    ? "Loading registered machines..."
                    : "Selecting a machine links this prediction to its history and pre-fills its type."
                }
              >
                <Select
                  id="predict-machine-id"
                  value={form.machine_id}
                  disabled={machinesLoading || submitting}
                  onChange={(e) => handleMachineSelect(e.target.value)}
                >
                  <option value="">None (Ad-hoc sensor input)</option>
                  {machines.map((m) => (
                    <option key={m.id} value={String(m.id)}>
                      {m.machine_code} — {m.name} (Type {m.machine_type})
                    </option>
                  ))}
                </Select>
              </FormField>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <FormField
                  label={featureSpecs.machine_type.name}
                  htmlFor="predict-type"
                  hint={featureSpecs.machine_type.hint}
                  error={fieldErrors.machine_type}
                >
                  <Select
                    id="predict-type"
                    value={form.machine_type}
                    disabled={submitting}
                    error={Boolean(fieldErrors.machine_type)}
                    onChange={(e) => handleFieldChange("machine_type", e.target.value)}
                  >
                    <option value="">Select type...</option>
                    {machineTypes.map((t) => (
                      <option key={t.code} value={t.code}>
                        {t.code} — {t.label}
                      </option>
                    ))}
                  </Select>
                </FormField>

                {NUMERIC_RULES.map((rule) => {
                  const spec = featureSpecs[rule.key];
                  return (
                    <FormField
                      key={rule.key}
                      label={spec.name}
                      htmlFor={`predict-${rule.key}`}
                      unit={spec.unit}
                      hint={spec.hint}
                      error={fieldErrors[rule.key]}
                    >
                      <Input
                        id={`predict-${rule.key}`}
                        type="number"
                        step="any"
                        min={rule.allowZero ? "0" : undefined}
                        placeholder="Enter value"
                        value={form[rule.key]}
                        disabled={submitting}
                        error={Boolean(fieldErrors[rule.key])}
                        onChange={(e) => handleFieldChange(rule.key, e.target.value)}
                      />
                    </FormField>
                  );
                })}
              </div>

              {submitError && (
                <div
                  role="alert"
                  className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs sm:text-sm text-rose-800 flex items-start gap-2"
                >
                  <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-rose-600" aria-hidden="true" />
                  <span>{submitError}</span>
                </div>
              )}

              <div className="pt-2 flex flex-wrap items-center gap-2.5 border-t border-slate-100">
                <Button type="submit" variant="primary" disabled={submitting}>
                  <Activity className="w-4 h-4" aria-hidden="true" />
                  {submitting ? "Running Prediction..." : "Run Prediction"}
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  onClick={handleReset}
                  disabled={submitting}
                >
                  <RotateCcw className="w-4 h-4" aria-hidden="true" />
                  Reset Form
                </Button>
              </div>
            </form>
          </CardContent>
        </Card>

        <PredictionResultCard
          result={result}
          submitting={submitting}
          machinesById={machinesById}
          referenceMeta={referenceMeta}
        />
      </div>
    </PageContainer>
  );
}
