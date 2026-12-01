"""Carga y validacion de configs/operations.yaml.

Regla: un `null` critico NUNCA se rellena en silencio.
  * allow_illustrative=False  -> ConfigError con la lista de parametros faltantes.
  * `scenario_label` describe el alcance de la config: REAL, SUPUESTO_DOCUMENTADO o ILUSTRATIVO.
  * allow_illustrative=True   -> usa `illustrative_value` y marca scenario_label="ILUSTRATIVO".
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping, Optional, Tuple

import yaml


class ConfigError(ValueError):
    """Parametro operativo critico ausente o invalido."""


@dataclass(frozen=True)
class CircuitSpec:
    circuit_id: str
    outbound: str
    ret: Optional[str]
    vehicle_class: str
    cycle_hours: Optional[float]      # None => usa default_cycle_hours


@dataclass(frozen=True)
class OpsConfig:
    config_version: str
    scenario_label: str                          # REAL | SUPUESTO_DOCUMENTADO | ILUSTRATIVO
    illustrative_fields: Tuple[str, ...]
    vehicle_seats: Mapping[str, float]
    default_vehicle_class: str
    default_cycle_hours: float
    occupancy_target: float
    physical_occupancy_limit: float
    hours_operation_day: float
    hours_effective_per_driver: float
    absenteeism_rate: float
    absenteeism_on_simultaneous: bool
    min_service_departures: int
    circuits: Tuple[CircuitSpec, ...]
    cost_unserved_passenger_cop: Optional[float] = None
    cost_excess_vehicle_day_cop: Optional[float] = None
    fleet_options: Mapping[str, dict] = field(default_factory=dict)
    legal_references: Tuple[dict, ...] = ()

    # ------------------------------------------------------------ consultas
    def resolve(self, route_id: str) -> Tuple[CircuitSpec, str]:
        """(circuito, direccion 'out'|'ret') de una ruta. Rutas no declaradas -> circuito propio."""
        for c in self.circuits:
            if route_id == c.outbound:
                return c, "out"
            if c.ret is not None and route_id == c.ret:
                return c, "ret"
        return CircuitSpec(route_id, route_id, None, self.default_vehicle_class, None), "out"

    def seats(self, spec: CircuitSpec) -> float:
        return float(self.vehicle_seats[spec.vehicle_class])

    def cycle(self, spec: CircuitSpec) -> float:
        return float(spec.cycle_hours if spec.cycle_hours is not None else self.default_cycle_hours)

    def require_costs(self) -> None:
        miss = [n for n in ("cost_unserved_passenger_cop", "cost_excess_vehicle_day_cop")
                if getattr(self, n) is None]
        if miss:
            raise ConfigError(f"Faltan costos criticos {miss}. Defina `value` en configs/operations.yaml "
                              "o ejecute con --allow-illustrative (salida marcada ILUSTRATIVO).")

    def require_fleet_costs(self) -> None:
        miss = [k for k, v in self.fleet_options.items() if v.get("cost_per_vehicle_day") is None]
        if miss or not self.fleet_options:
            raise ConfigError(f"Faltan costos por vehiculo-dia en fleet_options {miss}. "
                              "Defina `value` o use --allow-illustrative.")

    # ------------------------------------------------------------ escenarios
    def with_params(self, **kw) -> "OpsConfig":
        """Copia con parametros sustituidos. Ademas de los campos, admite:
        cycle_hours_scale (multiplica todos los ciclos) y seats_scale (multiplica asientos)."""
        kw = dict(kw)
        cfg = self
        if "cycle_hours_scale" in kw:
            f = float(kw.pop("cycle_hours_scale"))
            cfg = replace(cfg, default_cycle_hours=cfg.default_cycle_hours * f,
                          circuits=tuple(replace(c, cycle_hours=None if c.cycle_hours is None
                                                 else c.cycle_hours * f) for c in cfg.circuits))
        if "seats_scale" in kw:
            f = float(kw.pop("seats_scale"))
            cfg = replace(cfg, vehicle_seats={k: v * f for k, v in cfg.vehicle_seats.items()})
        if kw:
            cfg = replace(cfg, **kw)
        _validate(cfg)
        return cfg


def _validate(c: OpsConfig) -> None:
    errs = []
    if c.scenario_label not in {"REAL", "SUPUESTO_DOCUMENTADO", "ILUSTRATIVO"}:
        errs.append("scenario_label debe ser REAL, SUPUESTO_DOCUMENTADO o ILUSTRATIVO")
    if not 0 < c.occupancy_target <= 1:
        errs.append("occupancy_target debe estar en (0, 1]")
    if not 0 < c.physical_occupancy_limit <= 1:
        errs.append("physical_occupancy_limit debe estar en (0, 1]")
    if c.hours_operation_day <= 0:
        errs.append("hours_operation_day debe ser > 0")
    if c.default_cycle_hours <= 0:
        errs.append("default_round_trip_cycle_hours debe ser > 0")
    if c.hours_effective_per_driver <= 0:
        errs.append("hours_effective_per_driver debe ser > 0")
    if not 0 <= c.absenteeism_rate < 1:
        errs.append("absenteeism_rate debe estar en [0, 1)")
    if c.min_service_departures < 0:
        errs.append("min_service_departures debe ser >= 0")
    for k, v in c.vehicle_seats.items():
        if v <= 0:
            errs.append(f"asientos de '{k}' deben ser > 0")
    if c.default_vehicle_class not in c.vehicle_seats:
        errs.append("default_vehicle_class no esta en vehicle_classes")
    for s in c.circuits:
        if s.vehicle_class not in c.vehicle_seats:
            errs.append(f"circuito {s.circuit_id}: clase '{s.vehicle_class}' desconocida")
        if s.cycle_hours is not None and s.cycle_hours <= 0:
            errs.append(f"circuito {s.circuit_id}: ciclo debe ser > 0")
    if errs:
        raise ConfigError("Configuracion invalida: " + "; ".join(errs))


def _val(node, path: str, missing: list, used: list, allow: bool, optional: bool = False):
    """Lee un parametro `{value, illustrative_value, ...}` o un escalar."""
    if isinstance(node, dict) and ("value" in node or "illustrative_value" in node):
        v = node.get("value")
        if v is not None:
            return v
        if allow and node.get("illustrative_value") is not None:
            used.append(path)
            return node["illustrative_value"]
        if not optional:
            missing.append(path)
        return None
    if node is None:
        if not optional:
            missing.append(path)
        return None
    return node


def load_ops_config(source, allow_illustrative: bool = False) -> OpsConfig:
    """`source`: ruta a YAML o dict ya cargado."""
    raw = source if isinstance(source, dict) else yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    missing, used = [], []
    g = lambda name, **kw: _val(raw.get(name), name, missing, used, allow_illustrative, **kw)

    seats = {}
    for cls, spec in (raw.get("vehicle_classes") or {}).items():
        seats[cls] = _val(spec.get("seats"), f"vehicle_classes.{cls}.seats", missing, used, allow_illustrative)
    circuits = []
    for c in raw.get("circuits") or []:
        cyc = _val(c.get("round_trip_cycle_hours"), f"circuits.{c['id']}.round_trip_cycle_hours",
                   missing, used, allow_illustrative, optional=True)
        circuits.append(CircuitSpec(c["id"], c["outbound"], c.get("return"),
                                    c.get("vehicle_class", raw.get("default_vehicle_class")), cyc))
    params = dict(
        occupancy_target=g("occupancy_target"),
        physical_occupancy_limit=g("physical_occupancy_limit"),
        hours_operation_day=g("hours_operation_day"),
        default_cycle_hours=g("default_round_trip_cycle_hours"),
        min_service_departures=g("min_service_departures"),
        hours_effective_per_driver=g("hours_effective_per_driver"),
        absenteeism_rate=g("absenteeism_rate"),
        absenteeism_on_simultaneous=g("absenteeism_on_simultaneous"),
    )
    costs = raw.get("costs") or {}
    cu = _val(costs.get("cost_unserved_passenger_cop"), "costs.cost_unserved_passenger_cop",
              missing, used, allow_illustrative, optional=True)
    ce = _val(costs.get("cost_excess_vehicle_day_cop"), "costs.cost_excess_vehicle_day_cop",
              missing, used, allow_illustrative, optional=True)
    fleet = {}
    for name, opt in (raw.get("fleet_options") or {}).items():
        fleet[name] = dict(
            cost_per_vehicle_day=_val(opt.get("cost_per_vehicle_day"), f"fleet_options.{name}.cost_per_vehicle_day",
                                      missing, used, allow_illustrative, optional=True),
            carry_all_year=bool(opt.get("carry_all_year", False)),
            max_vehicles=opt.get("max_vehicles"),
            lead_time_days=opt.get("lead_time_days"))
    # costos y flota son opcionales aqui: se exigen de forma perezosa (require_costs / require_fleet_costs)
    critical = [m for m in missing]
    if critical:
        raise ConfigError(
            "Parametros operativos criticos sin valor verificado (null): " + ", ".join(critical) +
            ". Complete configs/operations.yaml con fuente y fecha, o ejecute con --allow-illustrative "
            "(toda la salida quedara marcada ILUSTRATIVO).")
    cfg = OpsConfig(
        config_version=str(raw.get("config_version", "unversioned")),
        scenario_label=("ILUSTRATIVO" if used else
                        str(raw.get("scenario_label", "REAL"))),
        illustrative_fields=tuple(used),
        vehicle_seats={k: float(v) for k, v in seats.items()},
        default_vehicle_class=raw.get("default_vehicle_class", next(iter(seats))),
        default_cycle_hours=float(params["default_cycle_hours"]),
        occupancy_target=float(params["occupancy_target"]),
        physical_occupancy_limit=float(params["physical_occupancy_limit"]),
        hours_operation_day=float(params["hours_operation_day"]),
        hours_effective_per_driver=float(params["hours_effective_per_driver"]),
        absenteeism_rate=float(params["absenteeism_rate"]),
        absenteeism_on_simultaneous=bool(params["absenteeism_on_simultaneous"]),
        min_service_departures=int(params["min_service_departures"]),
        circuits=tuple(circuits),
        cost_unserved_passenger_cop=None if cu is None else float(cu),
        cost_excess_vehicle_day_cop=None if ce is None else float(ce),
        fleet_options={k: {**v, "cost_per_vehicle_day": None if v["cost_per_vehicle_day"] is None
                           else float(v["cost_per_vehicle_day"])} for k, v in fleet.items()},
        legal_references=tuple(raw.get("legal_references") or ()),
    )
    _validate(cfg)
    return cfg


def as_ops_config(cfg, allow_illustrative: bool = False) -> OpsConfig:
    return cfg if isinstance(cfg, OpsConfig) else load_ops_config(cfg, allow_illustrative)
