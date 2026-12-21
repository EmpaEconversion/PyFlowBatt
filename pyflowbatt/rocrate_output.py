"""Write RO-Crate metadata for a batch PyFlowBatt analysis."""

from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from rocrate.model import ContextEntity, Person, SoftwareApplication
from rocrate.rocrate import ROCrate

from pyflowbatt.analysis import (
    EXTRA_INPUT_DESCRIPTIONS,
    INCLUDED_LABEL,
    OTHER_RAW_LABEL,
    OUTPUT_MISC_DESCRIPTIONS,
    _custom_eis_tag,
    _generic_eis_parts,
    _rel,
    data_description,
    get_sampleid_from_folderpath,
    plot_description,
    raw_description,
)
from pyflowbatt.config import CONFIG_FILENAME, PyFlowBattConfig, classify_technique_files
from pyflowbatt.media_types import media_type
from pyflowbatt.version import __title__, __url__, __version__

logger = logging.getLogger(__name__)

MEASUREMENT_LABELS: dict[str, str] = {
    "gcpl": "Galvanostatic Cycling with Potential Limitation",
    "ocv": "Open Circuit Voltage",
    "lsv_pre": "Linear Sweep Voltammetry (pre-cycling)",
    "lsv_post": "Linear Sweep Voltammetry (post-cycling)",
    "cv_pre": "Cyclic Voltammetry (pre-cycling)",
    "cv_post": "Cyclic Voltammetry (post-cycling)",
    "eis_pre": "Electrochemical Impedance Spectroscopy (pre-cycling, 0% SOC)",
    "eis_pre-50%SOC": "Electrochemical Impedance Spectroscopy (pre-cycling, 50% SOC)",
    "eis_post-50%SOC": "Electrochemical Impedance Spectroscopy (post-cycling, 50% SOC)",
    "eis_post": "Electrochemical Impedance Spectroscopy (post-cycling, 0% SOC)",
}


def _measurement_technique(label: str) -> str:
    """Technique name for a raw input label, including numbered EIS labels."""
    if label in MEASUREMENT_LABELS:
        return MEASUREMENT_LABELS[label]
    if parts := _generic_eis_parts(label):
        when, number = parts
        return f"Electrochemical Impedance Spectroscopy ({when} cycling, measurement {number})"
    if tag := _custom_eis_tag(label):
        return f"Electrochemical Impedance Spectroscopy ({tag})"
    return label


LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"

# BattINFO dataset terms: RO-Crate root dataset property
DATASET_TERMS = {
    "dcterms:title": "name",
    "dcterms:description": "description",
    "dcterms:license": "license",
    "schema:datePublished": "datePublished",
    "dcat:accessURL": "identifier",
}

# As DATASET_TERMS for individuals (people, orgs) which become their own entities
INDIVIDUALS_TERMS = {
    "dcterms:creator": "author",
    "dcterms:publisher": "publisher",
}


def _unwrap_len_1_list(entities: list) -> object | None:
    """Unwrap a one element list."""
    if not entities:
        return None
    return entities[0] if len(entities) == 1 else entities


def _output_description(label: str, path: Path) -> str | None:
    """Pick the description for a tracked output, by label and file type.

    Shared with the descriptions `analyse_sample` writes into BattINFO JSON-LD,
    so a plot and its companion data file get distinct, consistent wording.
    """
    if label == INCLUDED_LABEL:
        return OUTPUT_MISC_DESCRIPTIONS[label]
    if path.suffix == ".png":
        return plot_description(label)
    if path.suffix in (".parquet", ".csv"):
        return data_description(label)
    return OUTPUT_MISC_DESCRIPTIONS.get(label)


def _classify_inputs(
    sample_folder: Path, config: PyFlowBattConfig | None = None
) -> dict[str, list[Path]]:
    """Map measurement labels to their input files for one sample folder.

    Delegates to the same classifier `analyse_sample` uses, so RO-Crate output
    honors the same `pyflowbatt.toml` configuration. warn=False (default) avoids
    re-logging the ambiguity warnings `analyse_sample` already emitted earlier
    in the same run.
    """
    config = config or PyFlowBattConfig.load(sample_folder)
    return classify_technique_files(sample_folder, config)


def _add_license(crate: ROCrate, license_url: str = LICENSE_URL) -> None:
    """Describe the crate licence as a contextual entity, not just a bare URL."""
    properties = {"@type": "CreativeWork"}
    if license_url == LICENSE_URL:
        properties["name"] = "CC BY 4.0"
        properties["description"] = "Creative Commons Attribution 4.0 International License"
    license_entity = crate.add(ContextEntity(crate, identifier=license_url, properties=properties))
    crate.root_dataset["license"] = license_entity


def _iri(value: object) -> object:
    """Return the IRI of a JSON-LD node reference, or the value itself."""
    return value["@id"] if isinstance(value, dict) and "@id" in value else value


def _as_list(value: object) -> list:
    """Wrap a single JSON-LD value in a list."""
    return value if isinstance(value, list) else [value]


def _agreed_value(term: str, values: list[object]) -> object | None:
    """Return the value every sample agrees on, or None with a warning if they disagree."""
    distinct: list[object] = []
    for value in values:
        if value is not None and value not in distinct:
            distinct.append(value)
    if len(distinct) > 1:
        shown = [
            [
                node.get("schema:name") if isinstance(node, dict) else node
                for node in _as_list(value)
            ]
            if term in INDIVIDUALS_TERMS
            else value
            for value in distinct
        ]
        logger.warning(
            "Samples' BattINFO metadata disagree on %s, the RO-Crate uses its own value: %s",
            term,
            shown,
        )
    return distinct[0] if len(distinct) == 1 else None


def agreed_dataset_details(battinfo_docs: list[dict]) -> dict[str, object]:
    """Root dataset properties that every sample's BattINFO metadata agrees on.

    A term the samples disagree on is left out with a warning, so the crate keeps its own.
    """
    outputs = [out for doc in battinfo_docs if isinstance(out := doc.get("hasOutput"), dict)]
    details: dict[str, object] = {
        prop: _agreed_value(term, [_iri(out.get(term)) for out in outputs])
        for term, prop in DATASET_TERMS.items()
    }
    for term, prop in INDIVIDUALS_TERMS.items():
        details[prop] = _agreed_value(term, [out.get(term) for out in outputs])

    # Figure labels differ per sample, only the publication has to agree
    papers = [
        paper for out in outputs if isinstance(paper := out.get("schema:associatedMedia"), dict)
    ]
    citation = {
        "@id": _agreed_value("schema:associatedMedia", [paper.get("@id") for paper in papers]),
        "name": _agreed_value("dcterms:title", [paper.get("dcterms:title") for paper in papers])
        or _agreed_value("schema:citation", [out.get("schema:citation") for out in outputs]),
    }
    details["citation"] = {key: value for key, value in citation.items() if value} or None
    return {prop: value for prop, value in details.items() if value is not None}


def _add_individual(crate: ROCrate, node: dict) -> ContextEntity:
    """Add a person or organization and any affiliations as context entities."""
    name = str(node.get("schema:name", ""))
    identifier = node.get("@id") or f"#{quote(name)}"
    if existing := crate.get(identifier):
        return existing
    properties: dict[str, object] = {"name": name} if name else {}
    if "schema:Person" not in _as_list(node.get("@type")):
        return crate.add(
            ContextEntity(crate, identifier, properties={"@type": "Organization", **properties})
        )
    if affiliation := node.get("schema:affiliation"):
        properties["affiliation"] = _unwrap_len_1_list(
            [_add_individual(crate, org) for org in _as_list(affiliation)]
        )
    return crate.add(Person(crate, identifier, properties=properties))


def _add_citation(crate: ROCrate, citation: dict) -> None:
    """Link the crate to the publication."""
    properties = {"@type": "ScholarlyArticle"}
    if citation.get("name"):
        properties["name"] = citation["name"]
    crate.root_dataset["citation"] = crate.add(
        ContextEntity(crate, citation.get("@id") or "#publication", properties=properties)
    )


def _add_software_provenance(crate: ROCrate) -> None:
    """Record which PyFlowBatt release built the crate."""
    software = crate.add(
        SoftwareApplication(
            crate,
            identifier=__url__,
            properties={
                "name": __title__,
                "version": __version__,
                "url": {"@id": __url__},
            },
        )
    )
    crate.add_action(
        software,
        identifier="#pyflowbatt-run",
        object=crate.root_dataset,
        properties={
            "name": "RO-Crate created",
            "endTime": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    )


def write_rocrate(
    root_folder: Path,
    sample_folders: list[Path],
    tracked_by_sample_folder: dict[Path, dict[str, list[Path]]],
    tracked_extras_by_sample_folder: dict[Path, dict[str, list[Path]]] | None = None,
    fcids_by_sample_folder: dict[Path, str | None] | None = None,
    configs_by_sample_folder: dict[Path, PyFlowBattConfig] | None = None,
    sample_ids_by_sample_folder: dict[Path, str] | None = None,
    raw_inputs_by_sample_folder: dict[Path, dict[str, list[Path]]] | None = None,
    dataset_details: dict[str, object] | None = None,
    root_included: list[Path] | None = None,
    settings_files: list[str] | None = None,
) -> None:
    """Write ro-crate-metadata.json at root_folder describing all inputs and outputs.

    `raw_inputs_by_sample_folder` is what `analyse_sample` found, so the crate and the
    BattINFO JSON-LD describe the same files. Without it the folders are re-classified,
    which finds the same technique files but no unmatched raw data.

    `dataset_details` sets root dataset properties, by default the ones the samples'
    BattINFO metadata agree on. In it, `author` and `publisher` are BattINFO nodes, and
    `citation` is a dict with the `@id` and `name` of a publication.

    `root_included` are files outside the sample folders matched by include_files.
    `settings_files` are root-relative paths of resolved pyflowbatt.toml files that only
    exist in the zip, so they are described but never written to root_folder.
    """
    if dataset_details is None:
        dataset_details = agreed_dataset_details(
            [
                json.loads(path.read_text(encoding="utf-8"))
                for tracked in tracked_by_sample_folder.values()
                for path in tracked.get("metadata", [])
                if path.exists()
            ]
        )
    details = dataset_details
    pending_settings = set(settings_files or [])
    crate = ROCrate()
    crate.root_dataset["name"] = details.get("name", root_folder.name)
    crate.root_dataset["description"] = details.get(
        "description",
        f"Flow battery electrochemical analysis produced by PyFlowBatt for {root_folder.name}",
    )
    for prop in ("datePublished", "identifier"):
        if prop in details:
            crate.root_dataset[prop] = details[prop]
    for prop in INDIVIDUALS_TERMS.values():
        if prop in details:
            individuals = [_add_individual(crate, node) for node in _as_list(details[prop])]
            crate.root_dataset[prop] = _unwrap_len_1_list(individuals)
    if citation := details.get("citation"):
        _add_citation(crate, citation)
    _add_license(crate, str(details.get("license", LICENSE_URL)))
    _add_software_provenance(crate)

    all_sample_datasets = []

    for sample_folder in sample_folders:
        config = (configs_by_sample_folder or {}).get(sample_folder)
        sample_id = (sample_ids_by_sample_folder or {}).get(
            sample_folder
        ) or get_sampleid_from_folderpath(sample_folder, config)
        rel_sample = _rel(sample_folder, root_folder)

        fcid = fcids_by_sample_folder.get(sample_folder) if fcids_by_sample_folder else None
        description = f"Electrochemical cell measurements: {sample_folder.name}"
        if config and config.note:
            description += f". Note: {config.note}"
        sample_props: dict = {"name": sample_id, "description": description}
        if fcid:
            sample_props["identifier"] = fcid
        sample_dataset = crate.add_dataset(dest_path=rel_sample + "/", properties=sample_props)
        all_sample_datasets.append(sample_dataset)
        sample_file_entities = []

        inputs = (raw_inputs_by_sample_folder or {}).get(sample_folder) or _classify_inputs(
            sample_folder, config
        )
        input_entities: dict[str, list] = {}
        for label, raw_paths in inputs.items():
            label_entities = []
            for raw_path in raw_paths:
                if not raw_path.exists():
                    continue
                raw_props: dict = {
                    "name": raw_path.stem,
                    "encodingFormat": media_type(raw_path),
                }
                if label == OTHER_RAW_LABEL:
                    raw_props["description"] = raw_description(label, raw_path)
                else:
                    raw_props["measurementTechnique"] = _measurement_technique(label)
                raw_entity = crate.add_file(
                    str(raw_path), dest_path=_rel(raw_path, root_folder), properties=raw_props
                )
                label_entities.append(raw_entity)
                sample_file_entities.append(raw_entity)
            if label_entities:
                input_entities[label] = label_entities

        # Unmatched raw files weren't analysed, so nothing derives from them.
        all_input_entities = [
            e for label, ents in input_entities.items() if label != OTHER_RAW_LABEL for e in ents
        ]

        extras = (
            tracked_extras_by_sample_folder.get(sample_folder, {})
            if tracked_extras_by_sample_folder
            else {}
        )
        extra_entities: dict[str, list] = {}
        for label, paths in extras.items():
            desc = EXTRA_INPUT_DESCRIPTIONS.get(label, label)
            label_extra_ents = []
            for path in paths:
                if not path.exists():
                    continue
                ent = crate.add_file(
                    str(path),
                    dest_path=_rel(path, root_folder),
                    properties={
                        "name": path.name,
                        "encodingFormat": media_type(path),
                        "description": desc,
                    },
                )
                label_extra_ents.append(ent)
                # shared inputs living outside the sample folder (e.g. the root
                # publication info xlsx) stay out of the sample's hasPart
                if path.is_relative_to(sample_folder):
                    sample_file_entities.append(ent)
            if label_extra_ents:
                extra_entities[label] = label_extra_ents

        for label, paths in tracked_by_sample_folder.get(sample_folder, {}).items():
            if label == INCLUDED_LABEL:
                derived_from = None
            elif label == "metadata":
                derived_from = _unwrap_len_1_list(
                    [
                        ent
                        for extra_label in ("battinfo_xlsx", "pub_info")
                        for ent in extra_entities.get(extra_label, [])
                    ]
                )
            else:
                derived_from = _unwrap_len_1_list(
                    input_entities.get(label) or all_input_entities or []
                )
            for path in paths:
                if not path.exists():
                    continue
                props: dict = {"name": path.name, "encodingFormat": media_type(path)}
                if derived_from is not None:
                    props["wasDerivedFrom"] = derived_from
                desc = _output_description(label, path)
                if desc:
                    props["description"] = desc
                output_ent = crate.add_file(
                    str(path), dest_path=_rel(path, root_folder), properties=props
                )
                sample_file_entities.append(output_ent)

        settings_rel = _rel(sample_folder / CONFIG_FILENAME, root_folder)
        if settings_rel in pending_settings:
            pending_settings.discard(settings_rel)
            sample_file_entities.append(_add_settings_file(crate, settings_rel))

        sample_dataset["hasPart"] = sample_file_entities  # type: ignore[index]

    combined_summary = root_folder / "combined_summary.xlsx"
    if combined_summary.exists():
        crate.add_file(
            str(combined_summary),
            dest_path="combined_summary.xlsx",
            properties={
                "name": "combined_summary.xlsx",
                "encodingFormat": media_type(combined_summary),
                "wasDerivedFrom": _unwrap_len_1_list(all_sample_datasets),
                "description": "Combined per-sample summary across all cells",
            },
        )

    for path in root_included or []:
        crate.add_file(
            str(path),
            dest_path=_rel(path, root_folder),
            properties={
                "name": path.name,
                "encodingFormat": media_type(path),
                "description": OUTPUT_MISC_DESCRIPTIONS[INCLUDED_LABEL],
            },
        )

    for settings_rel in sorted(pending_settings):
        _add_settings_file(crate, settings_rel)

    with warnings.catch_warnings():
        # Settings files have no source on disk, they are written into the zip instead
        warnings.filterwarnings("ignore", message="No source for", category=UserWarning)
        crate.write(str(root_folder))


def _add_settings_file(crate: ROCrate, rel: str) -> object:
    """Describe a resolved pyflowbatt.toml without a source, so the crate never writes it."""
    return crate.add_file(
        None,
        dest_path=rel,
        properties={
            "name": CONFIG_FILENAME,
            "encodingFormat": media_type(Path(rel)),
            "description": EXTRA_INPUT_DESCRIPTIONS["settings"],
        },
    )
