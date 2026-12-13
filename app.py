
import ast
import json
import os
import zipfile
import tempfile

import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from chunker import extract_functions_from_source


st.set_page_config(
    page_title="Semantic Code Search Engine",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Semantic Code Search Engine")
st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .stButton > button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
    }

    div[data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
    }
    div[data-testid="stMetric"] {
    background-color: #e0e7ff;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #a5b4fc;
}

div[data-testid="stMetric"] label {
    color: #1e293b !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #1e3a8a !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
### Find the code you need using natural language.

Search Python functions by describing what they do.
Upload your own Python project or explore the built-in sample codebase.

**Powered by:** Sentence Transformers · AST Parsing · Cosine Similarity
""")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()



def create_index_from_zip(uploaded_zip):

    MAX_ZIP_SIZE = 20 * 1024 * 1024
    MAX_FILES = 500
    MAX_FILE_SIZE = 1 * 1024 * 1024
    MAX_TOTAL_SIZE = 50 * 1024 * 1024

    if uploaded_zip.size > MAX_ZIP_SIZE:
        raise ValueError("ZIP file must be smaller than 20 MB.")

    all_functions = []
    processed_files = 0

    with zipfile.ZipFile(uploaded_zip) as archive:

        files = [
            item for item in archive.infolist()
            if not item.is_dir()
        ]

        if len(files) > MAX_FILES:
            raise ValueError("ZIP contains too many files.")

        total_size = sum(item.file_size for item in files)

        if total_size > MAX_TOTAL_SIZE:
            raise ValueError("Uncompressed project is too large.")

        for item in files:

            if not item.filename.lower().endswith(".py"):
                continue

            if item.file_size > MAX_FILE_SIZE:
                continue

            try:
                source = archive.read(item).decode("utf-8")
                functions = extract_functions_from_source(source)

                processed_files += 1

                for fn in functions:

                    chunk = f"""
File: {item.filename}
Function Name: {fn['name']}
Docstring: {fn['doc']}
Code:
{fn['code']}
"""

                    embedding = model.encode(chunk)

                    all_functions.append({
                        "file": item.filename,
                        "name": fn["name"],
                        "doc": fn["doc"],
                        "line": fn["line"],
                        "code": fn["code"],
                        "embedding": embedding.tolist()
                    })

            except (UnicodeDecodeError, SyntaxError, ValueError):
                continue

    return all_functions, processed_files



search_mode = st.radio(
    "Choose search mode",
    ["Sample Codebase", "Upload Your Project"],
    horizontal=True
)


if search_mode == "Sample Codebase":

    with open("index.json", "r", encoding="utf-8") as f:
        all_functions = json.load(f)

else:

    uploaded_file = st.file_uploader(
        "Upload your Python project as a ZIP file",
        type=["zip"]
    )
    if uploaded_file is None:
        st.info("Please upload a ZIP file before indexing.")
        st.stop()

    if st.button("Index Uploaded Project"):

        try:
            with st.spinner("Extracting and indexing Python functions..."):
                indexed_functions, processed_files = create_index_from_zip(uploaded_file)

            st.session_state["processed_files"] = processed_files
            st.session_state["uploaded_index"] = indexed_functions
            st.session_state["uploaded_filename"] = uploaded_file.name

            st.success(
                f"Indexed {len(indexed_functions)} functions successfully!"
            )

            st.subheader("Project Indexing Summary")

            col1, col2, col3= st.columns(3)

            with col1:
                st.metric("Python Files Processed", processed_files)

            with col2:
                st.metric("Functions Indexed", len(indexed_functions))

            with col3:
                st.metric(
                "Project Size",
                f"{uploaded_file.size / (1024 * 1024):.2f} MB"
                 )


        except zipfile.BadZipFile:
            st.error(
    "Invalid ZIP file. Please upload a valid, non-empty ZIP archive containing Python files.")
            st.stop()

        except ValueError as e:
            st.error(str(e))
            st.stop()
      
    if "uploaded_index" not in st.session_state:
        st.info("Click 'Index Uploaded Project' to prepare your codebase.")
        st.stop()

    all_functions = st.session_state["uploaded_index"]

    if st.session_state.get("uploaded_filename") != uploaded_file.name:
        st.warning("This is a different ZIP file. Click Index Uploaded Project.")
        st.stop()


if not all_functions:
    st.warning(
        "No Python functions were found. "
        "Please upload a ZIP containing valid Python files with functions."
    )
    st.stop()

st.info(f"Total functions available for search: {len(all_functions)}")
st.markdown("### Try these example queries")

st.write(
    "- Verify user credentials\n"
    "- Check email address validity\n"
    "- Connect to database\n"
    "- Process payment"
)
query = st.text_input(
    "Enter your search query",
    placeholder="Example: verify login credentials",
    key="search_query"
)

if st.button("Clear Search"):
    st.session_state["search_query"] = ""
    st.rerun()

if st.button("Search"):

    if not query.strip():
        st.warning("Please enter a search query.")
        st.stop()

    query_embedding = model.encode([query])

    embeddings = [fn["embedding"] for fn in all_functions]

    scores = cosine_similarity(query_embedding, embeddings)[0]

    ranked_results = sorted(
        zip(all_functions, scores),
        key=lambda item: item[1],
        reverse=True
    )

    st.subheader("Search Results")

    if not ranked_results:
        st.warning("No functions found in this codebase.")
        st.stop()

    st.write(f"Your query: **{query}**")
    st.caption(
        f"Showing {min(len(ranked_results), 3)} closest results."
    )

    for i, (fn, score) in enumerate(ranked_results[:3], start=1):

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(f"### {i}. {fn['name']}")
                st.caption(f"File: {fn['file']}")

            with col2:
                st.metric("Similarity", f"{score:.2%}")

                if score >= 0.60:
                    st.success("Strong semantic match")
                elif score >= 0.40:
                    st.info("Moderate semantic match")
                else:
                    st.warning("Low semantic match")

            st.caption(f"Line: {fn.get('line', 'N/A')}")
            st.write(f"**Description:** {fn.get('doc', 'No description available')}")
            st.code(fn["code"], language="python")