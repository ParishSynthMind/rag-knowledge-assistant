#!/bin/sh
# Download the public RFC series (about 9,900 plain-text documents, ~540 MB) and its official index.
# RFCs may be copied and distributed in full (IETF Trust Legal Provisions). Nothing here needs an account.
set -e
DEST="${1:-corpus}"
mkdir -p "$DEST/rfc"
rsync -a --include='rfc[0-9]*.txt' --exclude='*' ftp.rfc-editor.org::rfcs-text-only "$DEST/rfc/"
curl -sSf -o "$DEST/rfc-index.xml" https://www.rfc-editor.org/rfc-index.xml
echo "$(ls "$DEST/rfc" | wc -l) RFC text files in $DEST/rfc"
