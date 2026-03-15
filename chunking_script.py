import os
import re

TARGET_ARTICLE_CHUNK_CHARS = 2200
MIN_ARTICLE_CHUNK_CHARS = 900

files_to_process = {
    "GDPR": "data/GDPR/el/gdpr.md",
    "NIS2": "data/NIS2/el/nis2.md"
}

output_dir = "chunks_output"
os.makedirs(output_dir, exist_ok=True)

header_re = re.compile(r'^(#{1,6})\s+(.*)')

# Recitals at the beginning, e.g. **(1)**
recital_re = re.compile(r'^\*\*\((\d+)\)\*\*\s*$')

# Top-level paragraph marker inside articles, e.g. 1. 2. 3.
top_paragraph_re = re.compile(r'^(\d+)\.(?:\s+|$)')


def normalize_blank_lines(text):
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def is_article_header(value):
    compact = value.replace("\xa0", " ").strip().lower()
    return compact.startswith("άρθρο")


def build_hierarchy(headers, marker=""):
    hierarchy_parts = [value for _, value in sorted(headers.items()) if value]
    if marker:
        hierarchy_parts.append(marker)
    return " > ".join(hierarchy_parts)


def format_chunk(law_name, headers, text, marker=""):
    final_chunk = f"Νομοθεσία: {law_name}\n"
    hierarchy_str = build_hierarchy(headers, marker)
    if hierarchy_str:
        final_chunk += f"Ιεραρχία: {hierarchy_str}\n"
    final_chunk += f"\n{text}\n"
    return final_chunk


def merge_article_blocks(blocks):
    merged = []
    pending_markers = []
    pending_lines = []

    for marker, block_text in blocks:
        normalized_text = normalize_blank_lines(block_text)
        if not normalized_text:
            continue

        candidate_lines = pending_lines + [normalized_text]
        candidate_text = normalize_blank_lines("\n\n".join(candidate_lines))
        candidate_markers = pending_markers + [marker]

        if not pending_lines:
            pending_lines = [normalized_text]
            pending_markers = [marker]
            continue

        if len(candidate_text) <= TARGET_ARTICLE_CHUNK_CHARS or len(normalize_blank_lines("\n\n".join(pending_lines))) < MIN_ARTICLE_CHUNK_CHARS:
            pending_lines = candidate_lines
            pending_markers = candidate_markers
            continue

        merged.append((pending_markers[:], normalize_blank_lines("\n\n".join(pending_lines))))
        pending_lines = [normalized_text]
        pending_markers = [marker]

    if pending_lines:
        trailing_text = normalize_blank_lines("\n\n".join(pending_lines))
        if merged and len(trailing_text) < MIN_ARTICLE_CHUNK_CHARS:
            previous_markers, previous_text = merged[-1]
            merged[-1] = (
                previous_markers + pending_markers,
                normalize_blank_lines(f"{previous_text}\n\n{trailing_text}")
            )
        else:
            merged.append((pending_markers[:], trailing_text))

    return merged


def format_marker_range(markers):
    non_empty_markers = [marker for marker in markers if marker]
    if not non_empty_markers:
        return ""
    if len(non_empty_markers) == 1:
        return non_empty_markers[0]
    return f"{non_empty_markers[0]}-{non_empty_markers[-1]}"

for law_name, filepath in files_to_process.items():
    if not os.path.exists(filepath):
        print(f"Skipping {filepath}, does not exist.")
        continue
        
    law_out_dir = os.path.join(output_dir, law_name)
    os.makedirs(law_out_dir, exist_ok=True)
    for existing_file in os.listdir(law_out_dir):
        if existing_file.endswith(".txt"):
            os.remove(os.path.join(law_out_dir, existing_file))
    
    with open(filepath, 'r', encoding='utf-8') as f:
        # Some files may have weird whitespace
        lines = f.readlines()
        
    headers = {1: "", 2: "", 3: "", 4: "", 5: "", 6: ""}
    current_marker = [""]
    current_text = []
    article_blocks = []
    chunk_counter = [1]
    in_article = False

    def save_chunk():
        text = normalize_blank_lines("\n".join(current_text))

        if text and text != current_marker[0]:
            filename = f"chunk_{chunk_counter[0]:04d}.txt"
            filepath_out = os.path.join(law_out_dir, filename)
            with open(filepath_out, 'w', encoding='utf-8') as out_f:
                out_f.write(format_chunk(law_name, headers, text, current_marker[0]))
            
            chunk_counter[0] += 1
            
        current_text.clear()

    def flush_article_block():
        block_text = normalize_blank_lines("\n".join(current_text))
        if block_text:
            article_blocks.append((current_marker[0], block_text))
        current_text.clear()

    def flush_article_chunks():
        flush_article_block()
        for markers, block_text in merge_article_blocks(article_blocks):
            filename = f"chunk_{chunk_counter[0]:04d}.txt"
            filepath_out = os.path.join(law_out_dir, filename)
            with open(filepath_out, 'w', encoding='utf-8') as out_f:
                out_f.write(format_chunk(law_name, headers, block_text, format_marker_range(markers)))
            chunk_counter[0] += 1
        article_blocks.clear()
        current_marker[0] = ""

    for line in lines:
        raw_line = line.strip()
        
        if not raw_line:
            # Διατηρούμε τη ροή κειμένου χωρίς να κάνουμε split σε κάθε κενή γραμμή.
            if current_text and current_text[-1] != "":
                current_text.append("")
            continue

        # Is it a header?
        h_match = header_re.match(raw_line)
        if h_match:
            if in_article:
                flush_article_chunks()
            else:
                save_chunk()
            level = len(h_match.group(1))
            val = h_match.group(2).strip()
            headers[level] = val
            for i in range(level + 1, 7):
                headers[i] = ""
            current_marker[0] = ""
            in_article = any(is_article_header(h) for h in headers.values() if h)
            continue

        if in_article:
            # Μέσα σε άρθρο: χτίζουμε πρώτα blocks ανά top-level παράγραφο
            # και μετά τα συγχωνεύουμε σε μεγαλύτερα chunks με όριο μεγέθους.
            top_match = top_paragraph_re.match(raw_line)
            if top_match:
                flush_article_block()
                current_marker[0] = f"{top_match.group(1)}."
                current_text.append(raw_line)
                continue
        else:
            # Εκτός άρθρων: split στις αιτιολογικές σκέψεις **(n)**.
            recital_match = recital_re.match(raw_line)
            if recital_match:
                save_chunk()
                current_marker[0] = f"**({recital_match.group(1)})**"
                current_text.append(raw_line)
                continue

        # Normal text
        current_text.append(raw_line)

    # save last chunk
    if in_article:
        flush_article_chunks()
    else:
        save_chunk()

print("Ολοκληρώθηκε η δημιουργία των chunks!")
