"""Hybrid RAG engine: keyword + meaning search, metadata filters, re-rank, and a refusal gate.

Modules:
    filters   - metadata filters and the question parser that turns "Proposed Standards from 2018" into exact filters
    store     - SQLite store (documents with metadata, chunks, full-text keyword index) plus the vector matrix
    search    - keyword search, meaning search, fusion, re-rank
    answer    - grounded answer with citations, or an honest "not in the knowledge base"
    corpus_rfc - loader for the public RFC series (thousands of real documents with official metadata)
    evaluate  - the trap-question test set scorer
"""
