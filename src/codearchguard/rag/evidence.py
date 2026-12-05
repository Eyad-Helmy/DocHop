"""Match retrieved evidence to the prepared graph and the current source files."""
from codearchguard.rag.doc_graph import doc_chunk_node_id
from codearchguard.rag.prepared import repository_fingerprint
from codearchguard.analysis.extractor import _git_snapshot
from codearchguard.analysis.source import physical_lines, read_source


def check_snapshot(repo, graph):
    if (repository_fingerprint(repo, graph.snapshot_options) != graph.content_fingerprint
            or _git_snapshot(repo)[0] != graph.commit_hash):
        raise ValueError("Repository changed during the question. Retry against the current checkout.")


def selection_metadata(result, hit):
    shared_state = getattr(result, "shared_state_chunk_id", None)
    if shared_state and hit.node.node_id == shared_state:
        return {"selection": "shared_state"}
    supplemental = getattr(result, "supplemental_chunk_ids", ())
    if supplemental and hit.node.node_id in supplemental:
        return {"selection": "supplemental"}
    return {}


def verify_hits(repo, graph, chunks, result):
    from codearchguard.rag.graph_scoped_retriever import _chunk_mentions_blast_symbol

    by_id = {chunk.id: chunk for chunk in chunks}
    scope = getattr(result, "blast_radius_symbols", None)
    verified = []
    files = {}
    for hit in result.results:
        chunk = by_id.get(hit.node.node_id)
        if chunk is None:
            continue
        records = graph.nodes if graph.snapshot_options.include_docs else graph.code_evidence
        record = records.get(doc_chunk_node_id(chunk))
        metadata = hit.node.metadata
        fields = ("source_file", "source_type", "owner_symbol_id", "start_line", "end_line")
        if any(metadata.get(field) != getattr(chunk, field) for field in fields):
            continue
        if (record is None or record.file != chunk.source_file or record.content != chunk.text
                or record.owner_symbol_id != chunk.owner_symbol_id or record.source_type != chunk.source_type
                or (record.start_line, record.end_line) != (chunk.start_line, chunk.end_line)
                or hit.node.text != chunk.text):
            continue
        if scope is not None and chunk.owner_symbol_id not in scope:
            if not ((chunk.source_type == "markdown" and _chunk_mentions_blast_symbol(chunk.text, scope))
                    or (chunk.source_type == "code" and hit.node.node_id == getattr(result, "shared_state_chunk_id", None))
                    or hit.node.node_id in getattr(result, "supplemental_chunk_ids", ())):
                continue
        path = (repo / chunk.source_file).resolve()
        if not path.is_relative_to(repo):
            continue
        if path not in files:
            try:
                files[path] = physical_lines(read_source(path))
            except (OSError, SyntaxError, UnicodeError):
                continue
        lines = files[path]
        if not 1 <= chunk.start_line <= chunk.end_line <= len(lines):
            continue
        span = lines[chunk.start_line - 1:chunk.end_line]
        if chunk.source_type == "code":
            numbers = chunk.retained_lines
            if (not numbers or numbers[0] < chunk.start_line or numbers[-1] > chunk.end_line
                    or any(b <= a for a, b in zip(numbers, numbers[1:]))):
                continue
            if "\n".join(lines[n - 1] for n in numbers).strip() != chunk.text:
                continue
        elif chunk.text not in "\n".join(span):
            if chunk.source_type != "docstring":
                continue
            # Python docstrings may be dedented. Every displayed line must
            # still occur on consecutive physical lines within the cited span.
            excerpt = [s.strip() for s in chunk.text.split("\n")]
            if not any(all(text in source for text, source in zip(excerpt, span[i:]))
                       for i in range(len(span) - len(excerpt) + 1)):
                continue
        verified.append(hit)
    return verified
