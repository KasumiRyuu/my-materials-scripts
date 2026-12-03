"""Compact XYZ headers and frame provenance stored in adjacent manifests."""

from bisect import bisect_right
import re

HEADER_FIELDS = ("Lattice", "energy", "virial", "volume", "temperature", "pbc", "config_type", "Properties")
FIELD_TOKEN = re.compile(
    rb'(?P<key>[A-Za-z_][A-Za-z_0-9]*)\s*=\s*'
    rb'(?P<value>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[^\s]+)'
)


def raw_fields(header):
    """Return raw value tokens, preserving quotes and every numeric character."""
    fields = {}
    end = 0
    for match in FIELD_TOKEN.finditer(header):
        if header[end:match.start()].strip():
            raise ValueError("Unparsed text in XYZ header")
        key = match["key"].decode("ascii")
        if key in fields:
            raise ValueError(f"Repeated XYZ field: {key}")
        fields[key] = match["value"]
        end = match.end()
    if header[end:].strip():
        raise ValueError("Unparsed trailing text in XYZ header")
    return fields


def compact_header(header):
    fields = raw_fields(header)
    missing = set(HEADER_FIELDS) - {"virial"} - fields.keys()
    if missing:
        raise ValueError(f"Missing required XYZ fields: {sorted(missing)}")
    newline = b"\r\n" if header.endswith(b"\r\n") else b"\n"
    return b" ".join(key.encode() + b"=" + fields[key] for key in HEADER_FIELDS if key in fields) + newline


class FrameSources:
    """Recover source/set/local-frame identities without extra XYZ header keys."""

    def __init__(self, manifest):
        self.records = manifest["sets"]
        self.ends = []
        cursor = 0
        for record in self.records:
            if record["frame_start"] != cursor or record["frame_stop"] - cursor != record["nframes"]:
                raise ValueError("Manifest frame ranges are not contiguous")
            cursor = record["frame_stop"]
            self.ends.append(cursor)
        if cursor != manifest["frames"]:
            raise ValueError("Manifest frame count mismatch")
        self.frames = cursor

    def at(self, index):
        if not 0 <= index < self.frames:
            raise ValueError(f"Frame index outside manifest: {index}")
        record = self.records[bisect_right(self.ends, index)]
        return record, index - record["frame_start"]
