"""Optional pyflowbatt.toml configuration: technique patterns, extensions, sample ID."""

from __future__ import annotations

import difflib
import functools
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from pyflowbatt.version import __version__

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "pyflowbatt.toml"
EIS_TAGS = ["pre", "pre-50%SOC", "post-50%SOC", "post"]
# Standard protocol layouts, keyed by (EIS count before, after cycling), in time order
_EIS_LAYOUTS: dict[tuple[int, int], tuple[list[str], list[str]]] = {
    (2, 2): (["pre", "pre-50%SOC"], ["post-50%SOC", "post"]),
    (1, 1): (["pre"], ["post"]),
}
DEFAULT_AREA_CM2 = 5.0  # fallback electrode area (cm^2) when no toml or BattINFO value exists
_LSV_NUMBER_RE = re.compile(r"_(\d+)_LSV_")
_STEP_NUMBER_RE = re.compile(r"_(\d+)_[A-Za-z]")
_EIS_TAG_RE = re.compile(r"^[A-Za-z0-9%.+-]+$")  # tags become part of output filenames

# ------------ Warning/error messages for reading in settings files ---------- #

_TOML_ERROR_LINE_RE = re.compile(r"at line (\d+)")
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TOML_TABLE_RE = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]")
_TOML_KEY_RE = re.compile(r"""^\s*["']?([^"'=\s]+)["']?\s*=""")


class ConfigError(ValueError):
    """A pyflowbatt.toml file that cannot be read."""


def _read_toml(path: Path) -> tuple[dict, str]:
    """Parse a config file into data and text, raising ConfigError naming the bad line."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        msg = f"Cannot read {path}: not saved as UTF-8 text ({e})"
        raise ConfigError(msg) from e
    try:
        return tomllib.loads(text), text
    except tomllib.TOMLDecodeError as e:
        msg = f"Cannot read {path}: {e}"
        lines = text.splitlines()
        line = None
        if (match := _TOML_ERROR_LINE_RE.search(str(e))) and int(match.group(1)) <= len(lines):
            lineno = int(match.group(1))
            line = lines[lineno - 1].strip()
            msg += f"\n  line {lineno}: {line}"
        msg += f"\n{_toml_error_hint(str(e), line)}"
        raise ConfigError(msg) from e


# tomllib error message fragment -> likely cause, checked in order
_TOML_ERROR_HINTS: list[tuple[str, str]] = [
    (
        "twice",
        "A [section] appears twice, or a setting with the same name sits above it. "
        "Check that you deleted the # in front of the [section] line above each setting you use, "
        "and that each [section] appears once.",
    ),
    ("Cannot overwrite a value", "This setting is set twice in this file: keep only one."),
    (
        "Unescaped '\\'",
        "A \\ inside double quotes starts an escape code. Use single quotes for text with "
        "backslashes, such as regexes and Windows paths, e.g. '^\\d+_.+$'.",
    ),
    ("Illegal character '\\n'", "A text value is missing its closing quote."),
    ("Unclosed array", "A list is missing its closing ], or a comma between items."),
    (
        "Invalid value",
        'Text values need quotes, e.g. model = "R0-(R1,CPE1)". Lists use [ ], '
        "true/false are lowercase, and numbers have no units.",
    ),
    (
        "Expected newline or end of document",
        "Only put one value after the =, with no units, e.g. area_cm2 = 5 not 5 cm2. "
        "A note after a value needs a # in front of it.",
    ),
]


def _toml_error_hint(error: str, line: str | None) -> str:
    """Likely cause of a TOML parse error, from the error message and the offending line."""
    for fragment, hint in _TOML_ERROR_HINTS:
        if fragment in error:
            return hint
    if line is not None and line.startswith("["):
        return "Section lines look like [eis], with nothing else on the line."
    if line is not None and "=" not in line:
        return (
            "This looks like an explanation line (## in the template). Explanations must "
            "stay commented: put the # back at the start of the line."
        )
    if "Expected '=' after a key" in error:
        return "Setting names before the = can't contain spaces, e.g. area_cm2 = 5."
    return (
        "Only delete the single # in front of a setting or [section] line, and check its "
        'value: text in quotes, lists in [ ], numbers bare, e.g. model = "R0-(R1,CPE1)".'
    )


_TECHNIQUE_KEYS: dict[str, str] = {
    "gcpl": "gcpl_patterns",
    "ocv": "ocv_patterns",
    "lsv": "lsv_patterns",
    "cv_pre": "cv_pre_patterns",
    "cv_post": "cv_post_patterns",
    "eis": "eis_patterns",
}

_CV_KEYS: dict[str, str] = {
    "v_med": "cv_v_med",
    "v_tol": "cv_v_tol",
    "min_r2": "cv_min_r2",
}


# Settings allowed in each section, "" for the top level; [eis_tags] takes any tag name
_SECTION_KEYS: dict[str, set[str]] = {
    "": {
        "sample_name",
        "sample_name_pattern",
        "note",
        "extensions",
        "extra_extensions",
        "lsv_threshold",
        "area_cm2",
        "assembled_resistance_ohm",
        "summary_n_cycles",
        "include_files",
        "inherit",
    },
    "extra_patterns": set(_TECHNIQUE_KEYS),
    "eis_tags": set(),
    "eis": {"model", "summary_params", "max_fit_error"},
    "cv": set(_CV_KEYS),
}


def _is_number(value: object) -> bool:
    """Check if value is an int or float."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _section(data: dict, name: str) -> dict:
    """Get the [name] table of a parsed config, empty if missing or not a table."""
    table = data.get(name, {})
    return table if isinstance(table, dict) else {}


def _setting_section(key: str) -> str | None:
    """Section a setting belongs in, "" for the top level, None if it isn't a setting."""
    return next((section for section, keys in _SECTION_KEYS.items() if key in keys), None)


def _misplaced_hint(key: str, home: str | None, *, is_table: bool) -> str:
    """Explain where a setting found in the wrong place belongs."""
    if is_table:
        sections = [name for name in _SECTION_KEYS if name]
        close = difflib.get_close_matches(key, sections, n=1)
        return f"unknown section, did you mean [{close[0]}]?" if close else "unknown section"
    if home is None and key in _SECTION_KEYS:
        return f"{key} is a section, so write it as a [{key}] line with its settings below"
    if home is None:
        close = difflib.get_close_matches(key, set().union(*_SECTION_KEYS.values()), n=1)
        return f"unknown setting, did you mean {close[0]}?" if close else "unknown setting"
    if home == "":
        return "it is a top-level setting, so move it above the first [section] line"
    return (
        f"it belongs under [{home}], so delete the # in front of the [{home}] line "
        f"above it, or move it there"
    )


def _key_line(text: str, section: str, key: str) -> int | None:
    """Line number of a key in a [section] ("" for the top level), or of a [key] line."""
    current = ""
    for lineno, line in enumerate(text.splitlines(), start=1):
        if match := _TOML_TABLE_RE.match(line):
            current = match.group(1).strip("\"'")
            if section == "" and current == key:
                return lineno
        elif current == section and (match := _TOML_KEY_RE.match(line)) and match.group(1) == key:
            return lineno
    return None


def _warn_misplaced_settings(data: dict, text: str, path: Path) -> None:
    """Warn about unknown settings and settings in the wrong section, saying where they belong."""
    tables = {"": data} | {name: _section(data, name) for name in _SECTION_KEYS if name}
    for section, table in tables.items():
        where = f"in [{section}]" if section else "at the top level"
        for key, value in table.items():
            home = _setting_section(key)
            is_table = section == "" and isinstance(value, dict)
            if (is_table and key in _SECTION_KEYS) or home == section:
                continue
            if section == "eis_tags" and home is None:
                continue
            hint = _misplaced_hint(key, home, is_table=is_table)
            lineno = _key_line(text, section, key)
            location = f"{path}, line {lineno}" if lineno else str(path)
            logger.warning("Ignoring %s %s (%s): %s", key, where, location, hint)


@functools.cache
def _warn_home_ignored(home_config: Path) -> None:
    """Warn once per run that settings are skipping the home config."""
    logger.warning(
        "Not using %s where a pyflowbatt.toml sets inherit = false, "
        "e.g. in a folder unpacked from a PyFlowBatt zip",
        home_config,
    )


def _toml_key(key: str) -> str:
    """Format a key as TOML, quoted only when it is not a bare key like v_med."""
    return key if _TOML_BARE_KEY_RE.match(key) else json.dumps(key)


def _toml_value(value: object) -> str:
    """Format a setting value as TOML."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    # JSON string escapes are valid in TOML basic strings
    return json.dumps(value, ensure_ascii=False)


@dataclass
class PyFlowBattConfig:
    r"""Configuration controlling how PyFlowBatt detects technique files and sample IDs.

    PyFlowBatt searches for files matching a glob 'pattern' plus an extension.

        Example `pyflowbatt.toml`:

        sample_name = "daves-new-sample-01"    # hard-code an explicit sample name
        sample_name_pattern = "^[A-Z]+-\\d+$"  # or a custom regex, if not hard-coded
        note = "Cycle 38 has missing data."     # added to the metadata

        extra_extensions = [".mgr"]
        # or fully replace the extension list:
        # extensions = [".mpr", ".mgr"]

        area_cm2 = 3.14   # electrode area used to normalise LSV resistance
        assembled_resistance_ohm = 25000   # external resistor value used in the cell assembly
        summary_n_cycles = [10, 20, 30, 40, 50]  # cycle counts reported in the summary sheet
        include_files = ["notes.txt", "photos/*.jpg"]  # extra files packaged with --zip

        [extra_patterns]
        eis  = ["*_EIS_*"]    # adds to the built-in *_PEIS_*
        gcpl = ["*_GCD_*"]

        [eis_tags]            # pin EIS files to tags, any name, instead of by layout
        "pre"  = ["*_02_PEIS_*"]
        "pre-20%SOC" = ["*_03_PEIS_*"]
        "post" = ["*_06_PEIS_*"]

        [eis]
        model = "L0-R0-(R1,CPE1)-(R2,CPE2)"  # any fasteis circuit string
        summary_params = ["R0.r", "R1.r"]    # fit parameters reported in the summary
        max_fit_error = 0.1  # fit-quality gate above which parameters aren't reported

        [cv]
        v_med = 0.5     # currents are averaged over v_med +- v_tol, in V
        v_tol = 0.02    # in V, if not set then 10% of the sweep width
        min_r2 = 0.8    # fit-quality gate below which capacitance isn't reported

    Config files are loaded in ascending priority order: `~/pyflowbatt.toml`
    (lab-wide defaults), the parent folder, then the sample folder itself.

    If ``area_cm2`` is left unset, pyflowbatt.analysis.get_area_cm2 falls back to the
    electrode area recorded in a BattINFO metadata file (if present) before finally
    falling back to :data:`DEFAULT_AREA_CM2`.

    If ``assembled_resistance_ohm`` is left unset, pyflowbatt.analysis.get_assembled_resistance_ohm
    falls back to an ElectricResistance measurement recorded in a BattINFO metadata file (if
    present) before finally falling back to parsing it out of a filename (e.g. ``..._25kOhm_...``).
    """

    gcpl_patterns: list[str] = field(default_factory=lambda: ["*_GCPL_*"])
    ocv_patterns: list[str] = field(default_factory=lambda: ["*_OCV_*"])
    lsv_patterns: list[str] = field(default_factory=lambda: ["*_LSV_*"])
    cv_pre_patterns: list[str] = field(default_factory=lambda: ["*_CVApre*", "*_CVpre*"])
    cv_post_patterns: list[str] = field(default_factory=lambda: ["*_CVApost*", "*_CVpost*"])
    eis_patterns: list[str] = field(default_factory=lambda: ["*_PEIS_*"])
    extensions: list[str] = field(default_factory=lambda: [".mpr"])
    # EIS tag -> glob patterns; unpinned files are tagged by protocol layout
    eis_tag_patterns: dict[str, list[str]] = field(default_factory=dict)
    eis_model: str = "L0-R0-(R1,CPE1)-(R2,CPE2)"  # fasteis circuit string fitted to EIS
    eis_summary_params: list[str] = field(default_factory=lambda: ["R0.r", "R1.r", "R2.r"])
    eis_max_fit_error: float = 0.1  # RMS fit error relative to |Z| above which EIS isn't reported
    sample_name_pattern: str = r"^\d+_.+_.+$"
    sample_name: str | None = None  # overrides pattern entirely
    note: str | None = None  # remark about the sample's data, added to the metadata
    lsv_threshold: int = 8  # numeric cutoff for pre/post when only one LSV file is found
    area_cm2: float | None = None  # None lets BattINFO/default resolve it
    assembled_resistance_ohm: float | None = None  # None lets BattINFO/default resolve it
    # [cv] table settings; defaults match pyflowbatt.cv.analyse's own defaults
    cv_v_med: float | None = None  # None uses the middle of the voltage sweep
    cv_v_tol: float | None = None  # None uses 10% of the sweep width
    cv_min_r2: float = 0.8  # fit-quality gate below which CV capacitance isn't reported
    # cycle counts reported in the summary sheet (N cycles avg. CE/EE/VE/capacity)
    summary_n_cycles: list[int] = field(default_factory=lambda: [10, 20, 30, 40, 50])
    # glob patterns for extra files described in the metadata and packaged with --zip
    include_files: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, folder: str | Path, *, home: Path | None = None) -> PyFlowBattConfig:
        """Load config from ~/pyflowbatt.toml, the parent folder, and the sample folder.

        A file setting ``inherit = false`` is complete on its own, so the files below it
        in priority are skipped. Returns a config with only built-in defaults when no
        config file exists.
        """
        folder = Path(folder).resolve()
        home = home if home is not None else Path.home()
        config = cls()

        # Check three locations in ascending priority order:
        # home dir (lab-wide default), parent folder, sample folder itself.
        candidates = [
            home / CONFIG_FILENAME,
            folder.parent / CONFIG_FILENAME,
            folder / CONFIG_FILENAME,
        ]
        parsed = [(path, *_read_toml(path)) for path in candidates if path.is_file()]
        for i in range(len(parsed) - 1, 0, -1):
            if parsed[i][1].get("inherit") is False:
                if any(path == candidates[0] for path, _, _ in parsed[:i]):
                    _warn_home_ignored(candidates[0])
                parsed = parsed[i:]
                break

        for path, data, text in parsed:
            logger.debug("Loading PyFlowBatt config from %s", path)
            config._apply_toml(path, data, text)

        return config

    def all_patterns(self) -> list[str]:
        """All unique glob strings (stem pattern x extension) across every technique."""
        seen: set[str] = set()
        result: list[str] = []
        for patterns in (
            self.gcpl_patterns,
            self.ocv_patterns,
            self.lsv_patterns,
            self.cv_pre_patterns,
            self.cv_post_patterns,
            self.eis_patterns,
        ):
            for p in patterns:
                for ext in self.extensions:
                    full = f"{p}{ext}"
                    if full not in seen:
                        seen.add(full)
                        result.append(full)
        return result

    def to_resolved_toml(self) -> str:
        """Write these settings as a pyflowbatt.toml that needs no other config file.

        Only settings that differ from the defaults are written, and inherit = false
        stops home and parent configs filling in the rest when it is loaded.
        """
        defaults = PyFlowBattConfig()
        lines = [
            f"## Settings PyFlowBatt {__version__} used here, combining all pyflowbatt.toml files.",
            "## inherit = false: no other pyflowbatt.toml is combined with this one.",
            "inherit = false",
        ]
        for key in (
            "sample_name",
            "sample_name_pattern",
            "note",
            "extensions",
            "lsv_threshold",
            "area_cm2",
            "assembled_resistance_ohm",
            "summary_n_cycles",
            "include_files",
        ):
            value = getattr(self, key)
            if value is not None and value != getattr(defaults, key):
                lines.append(f"{key} = {_toml_value(value)}")

        sections: dict[str, dict[str, object]] = {
            "extra_patterns": {
                toml_key: [p for p in getattr(self, attr) if p not in getattr(defaults, attr)]
                for toml_key, attr in _TECHNIQUE_KEYS.items()
            },
            "eis_tags": dict(self.eis_tag_patterns),
            "eis": {
                "model": self.eis_model,
                "summary_params": self.eis_summary_params,
                "max_fit_error": self.eis_max_fit_error,
            },
            "cv": {toml_key: getattr(self, attr) for toml_key, attr in _CV_KEYS.items()},
        }
        section_defaults: dict[str, dict[str, object]] = {
            "eis": {
                "model": defaults.eis_model,
                "summary_params": defaults.eis_summary_params,
                "max_fit_error": defaults.eis_max_fit_error,
            },
            "cv": {toml_key: getattr(defaults, attr) for toml_key, attr in _CV_KEYS.items()},
        }
        for name, table in sections.items():
            changed = {
                key: value
                for key, value in table.items()
                if value != [] and value != section_defaults.get(name, {}).get(key)
            }
            if changed:
                lines += ["", f"[{name}]"]
                lines += [f"{_toml_key(key)} = {_toml_value(v)}" for key, v in changed.items()]
        return "\n".join(lines) + "\n"

    def _apply_toml(self, path: Path, data: dict, text: str) -> None:
        """Merge a single parsed TOML config file into this config (mutates in place)."""
        _warn_misplaced_settings(data, text, path)
        if "inherit" in data and not isinstance(data["inherit"], bool):
            logger.warning("Ignoring bad inherit in %s (expected true or false)", path)

        extra = _section(data, "extra_patterns")
        for toml_key, attr in _TECHNIQUE_KEYS.items():
            if toml_key in extra:
                values = extra[toml_key]
                if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                    logger.warning(
                        "Ignoring bad extra_patterns.%s in %s (expected list of strings)",
                        toml_key,
                        path,
                    )
                    continue
                current: list[str] = getattr(self, attr)
                for v in values:
                    if v not in current:
                        current.append(v)

        eis_tags = _section(data, "eis_tags")
        for tag, values in eis_tags.items():
            if _setting_section(tag) is not None:
                continue  # a misplaced setting, already warned about
            if not _EIS_TAG_RE.match(tag):
                logger.warning(
                    "Ignoring eis_tags.%s in %s (tags may only use letters, digits and %%.+-)",
                    tag,
                    path,
                )
                continue
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                logger.warning(
                    "Ignoring bad eis_tags.%s in %s (expected list of strings)", tag, path
                )
                continue
            self.eis_tag_patterns[tag] = list(values)

        eis = _section(data, "eis")
        if "model" in eis:
            if isinstance(eis["model"], str):
                self.eis_model = eis["model"]
            else:
                logger.warning("Ignoring bad eis.model in %s (expected string)", path)
        if "summary_params" in eis:
            values = eis["summary_params"]
            if isinstance(values, list) and all(isinstance(v, str) for v in values):
                self.eis_summary_params = list(values)
            else:
                logger.warning(
                    "Ignoring bad eis.summary_params in %s (expected list of strings)", path
                )
        if "max_fit_error" in eis:
            if _is_number(eis["max_fit_error"]):
                self.eis_max_fit_error = float(eis["max_fit_error"])
            else:
                logger.warning("Ignoring bad eis.max_fit_error in %s (expected number)", path)

        for key in ("extensions", "extra_extensions", "include_files"):
            if key in data:
                values = data[key]
                if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                    logger.warning("Ignoring bad %s in %s (expected list of strings)", key, path)
                    continue
                if key == "extensions":
                    self.extensions = list(values)
                else:
                    current = self.include_files if key == "include_files" else self.extensions
                    for v in values:
                        if v not in current:
                            current.append(v)

        if "lsv_threshold" in data:
            if isinstance(data["lsv_threshold"], int):
                self.lsv_threshold = data["lsv_threshold"]
            else:
                logger.warning("Ignoring bad lsv_threshold in %s (expected int)", path)

        if "area_cm2" in data:
            if _is_number(data["area_cm2"]):
                self.area_cm2 = float(data["area_cm2"])
            else:
                logger.warning("Ignoring bad area_cm2 in %s (expected number)", path)

        if "assembled_resistance_ohm" in data:
            if _is_number(data["assembled_resistance_ohm"]):
                self.assembled_resistance_ohm = float(data["assembled_resistance_ohm"])
            else:
                logger.warning(
                    "Ignoring bad assembled_resistance_ohm in %s (expected number)", path
                )

        if "summary_n_cycles" in data:
            values = data["summary_n_cycles"]
            if isinstance(values, list) and all(_is_number(v) for v in values):
                self.summary_n_cycles = [int(v) for v in values]
            else:
                logger.warning(
                    "Ignoring bad summary_n_cycles in %s (expected list of numbers)", path
                )

        cv = _section(data, "cv")
        for toml_key, attr in _CV_KEYS.items():
            if toml_key in cv:
                if _is_number(cv[toml_key]):
                    setattr(self, attr, float(cv[toml_key]))
                else:
                    logger.warning("Ignoring bad cv.%s in %s (expected number)", toml_key, path)

        if "sample_name" in data:
            if isinstance(data["sample_name"], str):
                self.sample_name = data["sample_name"]
            else:
                logger.warning("Ignoring bad sample_name in %s (expected string)", path)

        if "sample_name_pattern" in data:
            if isinstance(data["sample_name_pattern"], str):
                self.sample_name_pattern = data["sample_name_pattern"]
            else:
                logger.warning("Ignoring bad sample_name_pattern in %s (expected string)", path)

        if "note" in data:
            if isinstance(data["note"], str):
                self.note = data["note"].strip() or None
            else:
                logger.warning("Ignoring bad note in %s (expected string)", path)


TEMPLATE_TOML = """\
## pyflowbatt.toml: optional PyFlowBatt configuration.
##
## HOW TO EDIT THIS FILE
## A '#' at the start of a line comments it out
## Lines starting with ## are explanations: leave them as comments
## Lines starting with # are settings: you can remove the # and edit the value
## Some settings are under a [section] line, like [eis]
## You need to uncomment the [section] to use those settings
##
## You can put config files in:
## The home folder (~/pyflowbatt.toml): will apply EVERYWHERE
## The parent folder: applies to every sample folder inside
## The sample folder itself: only applies to that sample
## On conflicts, sample takes priority, then parent, then home.
## You can stop this behaviour and only use this file by setting inherit to false
# inherit = false

## --- Sample name (default: reads from battinfo, otherwise uses folder name) ---
# sample_name = "daves-new-sample-01"      # hard-code an explicit sample name
# sample_name_pattern = "^[A-Z]+-\\\\d+$"  # or a custom regex, if not hard-coded

## --- Note about data, e.g. a problem during the measurement ---
## Added to the sample's BattINFO metadata and the RO-Crate.
# note = "Cycle 38 has missing data."

## --- File extensions searched for technique files ---
# extra_extensions = [".mgr"]      # add extra extensions to the default [".mpr"]
# extensions = [".mpr", ".mgr"]    # or fully replace the extension list instead of adding to it

## --- LSV pre/post split: file numbers below this are "pre", at/above are "post" ---
# lsv_threshold = 8

## --- Electrode area (cm^2), used to normalise LSV resistance ---
# area_cm2 = 5

## --- Assembled/external resistance (ohms) ---
# assembled_resistance_ohm = 25000

## --- Cycle counts reported in the summary sheet ---
# summary_n_cycles = [10, 20, 30, 40, 50]

## --- Extra files to package with --zip ---
## Glob patterns, matched in each sample folder this file applies to.
## Otherwise only files used in analysis get zipped
# include_files = ["notes.txt", "photos/*.jpg"]

## --- Extra filename glob patterns per technique (added to the built-in patterns below) ---
# [extra_patterns]
# gcpl    = ["*_cycling_*"]                  # built-in: *_GCPL_*
# ocv     = ["*_rest_*"]                     # built-in: *_OCV_*
# lsv     = ["*_linear-sweep_*"]             # built-in: *_LSV_*
# cv_pre  = ["*_cyclic-voltammetry-pre_*"]   # built-in: *_CVApre*, *_CVpre*
# cv_post = ["*_cyclic-voltammetry-post_*"]  # built-in: *_CVApost*, *_CVpost*
# eis     = ["*_impedance_*"]                # built-in: *_PEIS_*

## --- Pin EIS files to specific tags (default: tagged by protocol layout) ---
## Standard tags: "pre", "pre-50%SOC", "post-50%SOC", "post".
## Any other name made of letters, digits and %.+- also works, e.g. "pre-20%SOC".
## Each tag gets its own row in the summary sheet.
## Unpinned EIS files are split before/after cycling and fill the unused standard
## tags of a standard layout (2 before + 2 after, or 1 + 1). Pinned standard tags
## count towards the layout, custom tags don't. If the unpinned files then fit no
## standard layout, they all get numbered tags instead: pre_1, post_1, post_2, ...
## e.g. pinning "pre-20%SOC" to one of four standard files leaves 1 + 2, so the
## other three become pre_1, post_1, post_2.
# [eis_tags]
# "pre"  = ["*_02_PEIS_*"]
# "pre-20%SOC" = ["*_03_PEIS_*"]
# "post" = ["*_06_PEIS_*"]

## --- EIS equivalent circuit model ---
## Any fasteis circuit string e.g. "R0-(R1,CPE1)", or a built-in name like "randles".
## Only models in the fasteis ML library get automatic initial fit parameters.
## See https://empaeconversion.github.io/fasteis/models/
## summary_params lists the fit parameters reported in the summary for each EIS tag,
## named as in the EIS sheet, e.g. ["R0.r", "R1.r", "CPE1.alpha"].
## max_fit_error is the RMS distance between fit and data relative to |Z|, e.g. 0.1 is
## 10% off on average. Fits worse than this are plotted but not reported.
# [eis]
# model = "L0-R0-(R1,CPE1)-(R2,CPE2)"
# summary_params = ["R0.r", "R1.r", "R2.r"]
# max_fit_error = 0.1

## --- CV analysis parameters ---
## Up and downsweep currents are averaged over v_med +- v_tol (in V).
## If not set, defaults to the midpoint and 10% width of the sweep.
# [cv]
# v_med = 0.5
# v_tol = 0.02
# min_r2 = 0.8     # fit-quality gate below which capacitance isn't reported
"""


def write_template_config(folder: str | Path) -> Path:
    """Write a fully-commented pyflowbatt.toml template into `folder`.

    Raises FileExistsError if a pyflowbatt.toml already exists there — never overwrites.
    """
    folder = Path(folder)
    path = folder / CONFIG_FILENAME
    if path.exists():
        msg = f"{path} already exists, not overwriting"
        raise FileExistsError(msg)
    path.write_text(TEMPLATE_TOML, encoding="utf-8")
    return path


def _step_number(path: Path) -> int | None:
    """Technique step number from an EC-Lab filename, e.g. 5 for `cell_05_PEIS_C01`.

    Takes the last match so a run counter earlier in the name (`..._50Cycles_2_02_PEIS_CE5`)
    doesn't win over the step number.
    """
    matches = _STEP_NUMBER_RE.findall(path.stem)
    return int(matches[-1]) if matches else None


def _glob_many(folder: Path, patterns: list[str], extensions: list[str]) -> list[Path]:
    """All files in folder matching any pattern x extension combo, de-duplicated."""
    seen: set[Path] = set()
    result: list[Path] = []
    for pattern in patterns:
        for ext in extensions:
            for p in folder.glob(f"{pattern}{ext}"):
                if p not in seen:
                    seen.add(p)
                    result.append(p)
    return result


def classify_technique_files(
    folder: str | Path,
    config: PyFlowBattConfig,
    *,
    warn: bool = False,
) -> dict[str, list[Path]]:
    """Classify technique files in `folder` according to `config`.

    Returns a dict with only the keys that had a match, drawn from: gcpl, ocv,
    lsv_pre, lsv_post, cv_pre, cv_post, eis_pre, eis_pre-50%SOC, eis_post-50%SOC,
    eis_post. Each value is the single-element list of the file selected for that
    label (largest-by-size for gcpl, first-match for ocv/cv, numeric pre/post split
    for lsv, `eis_tag_patterns` then positional tagging for eis).

    Pass warn=True to emit the ambiguity warnings analyse_sample historically
    logged inline. Call this with warn=True only once per sample per run (the
    RO-Crate writer re-classifies the same folder later and should pass warn=False
    to avoid duplicate log lines).
    """
    folder = Path(folder)
    result: dict[str, list[Path]] = {}

    gcpl_files = _glob_many(folder, config.gcpl_patterns, config.extensions)
    if gcpl_files:
        result["gcpl"] = [max(gcpl_files, key=lambda x: x.stat().st_size)]

    ocv_files = _glob_many(folder, config.ocv_patterns, config.extensions)
    if ocv_files:
        if warn and len(ocv_files) > 1:
            logger.warning("More than one OCV file, only reading %s", ocv_files[0].stem)
        result["ocv"] = [ocv_files[0]]

    lsv_files = _glob_many(folder, config.lsv_patterns, config.extensions)
    if lsv_files:
        numbers = [
            int(m.group(1)) if (m := _LSV_NUMBER_RE.search(f.stem)) else 0 for f in lsv_files
        ]
        lsv_sorted = [f for _, f in sorted(zip(numbers, lsv_files, strict=True))]
        if warn and len(lsv_sorted) > 2:
            logger.warning(
                "More than two LSV files, assuming %d is pre and %d is post",
                numbers[0],
                numbers[-1],
            )
        if len(lsv_sorted) == 1:
            p = "pre" if numbers[0] < config.lsv_threshold else "post"
            result[f"lsv_{p}"] = [lsv_sorted[0]]
        else:
            result["lsv_pre"] = [lsv_sorted[0]]
            result["lsv_post"] = [lsv_sorted[-1]]

    cv_pre_files = _glob_many(folder, config.cv_pre_patterns, config.extensions)
    if cv_pre_files:
        if warn and len(cv_pre_files) > 1:
            logger.warning("More than one CV file, only reading %s", cv_pre_files[0].stem)
        result["cv_pre"] = [cv_pre_files[0]]

    cv_post_files = _glob_many(folder, config.cv_post_patterns, config.extensions)
    if cv_post_files:
        if warn and len(cv_post_files) > 1:
            logger.warning("More than one CV file, only reading %s", cv_post_files[0].stem)
        result["cv_post"] = [cv_post_files[0]]

    gcpl_file = result["gcpl"][0] if "gcpl" in result else None
    result.update(_classify_eis(folder, config, gcpl_file, warn=warn))

    return result


def _classify_eis(
    folder: Path, config: PyFlowBattConfig, gcpl_file: Path | None, *, warn: bool
) -> dict[str, list[Path]]:
    """Tag EIS files, splitting them around the main cycling step.

    Files pinned by `eis_tag_patterns` win; any remaining files are tagged by
    :func:`_eis_order_and_tags`, with pinned standard tags counted in the layout.
    """
    result: dict[str, list[Path]] = {}
    pinned: set[Path] = set()
    for tag, patterns in config.eis_tag_patterns.items():
        if not patterns:
            continue
        matches = sorted(_glob_many(folder, patterns, config.extensions))
        if not matches:
            if warn:
                logger.warning("No file matches eis_tags.%s %s", tag, patterns)
            continue
        if warn and len(matches) > 1:
            logger.warning(
                "More than one file matches eis_tags.%s, only reading %s", tag, matches[0].stem
            )
        result[f"eis_{tag}"] = [matches[0]]
        pinned.add(matches[0])

    eis_files = sorted(_glob_many(folder, config.eis_patterns, config.extensions))
    free_files = [f for f in eis_files if f not in pinned]
    if not free_files:
        return result

    taken = {tag for tag in EIS_TAGS if f"eis_{tag}" in result}
    ordered, tags = _eis_order_and_tags(free_files, gcpl_file, taken=taken, warn=warn)
    for tag, f in zip(tags, ordered, strict=False):
        result[f"eis_{tag}"] = [f]
    return result


def _start_time(path: Path) -> float | None:
    """Get start time in unix seconds, None if the file has no usable time."""
    from pyflowbatt.read import read_to_bdf  # noqa: PLC0415

    try:
        return float(read_to_bdf(path)["Unix Time / s"].iloc[0])
    except Exception as e:  # noqa: BLE001  unreadable file = no timestamp
        logger.warning("Could not read start time from %s: %s: %s", path.name, type(e).__name__, e)
        return None


def _eis_sort_keys(
    eis_files: list[Path], gcpl_file: Path | None
) -> tuple[list[float] | None, float | None]:
    """Put the EIS files and the cycling step on one common scale for ordering.

    Filename step numbers are used when every file has one, as reading them is free.
    Otherwise the acquisition timestamps inside the files are used, which is
    authoritative but has to parse the (potentially large) cycling file.
    """
    gcpl_step = _step_number(gcpl_file) if gcpl_file else None
    steps = [_step_number(f) for f in eis_files]
    if gcpl_step is not None and all(step is not None for step in steps):
        return [float(step) for step in steps if step is not None], float(gcpl_step)

    gcpl_time = _start_time(gcpl_file) if gcpl_file else None
    times = [_start_time(f) for f in eis_files]
    if gcpl_time is not None and all(time is not None for time in times):
        logger.debug("No step numbers in EIS filenames, ordering by acquisition time")
        return [time for time in times if time is not None], gcpl_time

    return None, None


def _eis_order_and_tags(
    eis_files: list[Path],
    gcpl_file: Path | None,
    *,
    taken: set[str] | None = None,
    warn: bool,
) -> tuple[list[Path], list[str]]:
    """Order EIS files by when they ran and tag them by the protocol's layout.

    Two before and two after cycling is the standard protocol (0% and 50% SOC, each
    side); one before and one after is the early protocol (0% SOC either side).
    Standard tags in `taken` are already pinned to other files: they count towards
    the layout, and `eis_files` fill the rest. Any other layout can't be mapped onto
    the SOC-specific tags, so files get numbered `pre_N`/`post_N` tags instead.
    Falls back to filename order when neither step numbers nor timestamps are readable.
    """
    taken = taken or set()
    keys, gcpl_key = _eis_sort_keys(eis_files, gcpl_file)
    if keys is None or gcpl_key is None:
        if warn:
            logger.warning(
                "Cannot tell which EIS files are before/after cycling, tagging in filename order"
            )
        return eis_files, [tag for tag in EIS_TAGS if tag not in taken]

    ordered = [f for _, f in sorted(zip(keys, eis_files, strict=True))]
    before = [key for key in keys if key < gcpl_key]
    after = [key for key in keys if key >= gcpl_key]
    n_pre_taken = sum(tag.startswith("pre") for tag in taken)
    n_post_taken = len(taken) - n_pre_taken
    layout = _EIS_LAYOUTS.get((len(before) + n_pre_taken, len(after) + n_post_taken))
    if layout:
        pre_tags = [tag for tag in layout[0] if tag not in taken]
        post_tags = [tag for tag in layout[1] if tag not in taken]
        # A pinned tag outside the layout, e.g. pre-50%SOC in the early protocol, won't fit
        if len(pre_tags) == len(before) and len(post_tags) == len(after):
            return ordered, pre_tags + post_tags

    if warn:
        logger.warning(
            "Unexpected EIS layout (%d before and %d after cycling), "
            "tagging them pre_N/post_N instead of by state of charge",
            len(before),
            len(after),
        )
    tags = [f"pre_{i}" for i in range(1, len(before) + 1)]
    tags += [f"post_{i}" for i in range(1, len(after) + 1)]
    return ordered, tags
