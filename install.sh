#!/bin/sh
set -eu

REPO=${IVONAR_REPO:-LuisOezdem/ivonar-inference}
VERSION=${IVONAR_VERSION:-latest}
INSTALL_DIR=${IVONAR_INSTALL_DIR:-"$HOME/.ivonar/bin"}

fail() {
    echo "ivonar install: $*" >&2
    exit 1
}

os=$(uname -s)
arch=$(uname -m)
case "$os/$arch" in
    Linux/x86_64 | Linux/amd64) target=x86_64-unknown-linux-gnu ;;
    Linux/aarch64 | Linux/arm64) target=aarch64-unknown-linux-gnu ;;
    Darwin/arm64 | Darwin/aarch64) target=aarch64-apple-darwin ;;
    Darwin/x86_64)
        if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
            target=aarch64-apple-darwin
        else
            fail "Intel Macs have no prebuilt binary; build from source with cargo build --release in ./rust"
        fi
        ;;
    *) fail "no prebuilt binary for $os $arch" ;;
esac

if [ "$VERSION" = "latest" ]; then
    base="https://github.com/$REPO/releases/latest/download"
else
    base="https://github.com/$REPO/releases/download/$VERSION"
fi
asset="ivonar-$target.tar.gz"

fetch() {
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 -o "$2" "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$2" "$1"
    else
        fail "curl or wget is required"
    fi
}

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d ' ' -f 1
    else
        fail "sha256sum or shasum is required"
    fi
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'rm -rf "$tmp"; exit 130' INT TERM

echo "Downloading $asset"
fetch "$base/$asset" "$tmp/$asset" || fail "download of $base/$asset failed"
fetch "$base/SHA256SUMS.txt" "$tmp/SHA256SUMS.txt" || fail "download of the checksums failed"

expected=$(awk -v name="$asset" '{ file = $2; sub(/^\*/, "", file); if (file == name) print $1 }' "$tmp/SHA256SUMS.txt")
[ -n "$expected" ] || fail "$asset is not listed in SHA256SUMS.txt"
actual=$(sha256 "$tmp/$asset")
[ "$expected" = "$actual" ] || fail "checksum mismatch for $asset (expected $expected, got $actual)"
echo "Checksum verified"

tar xzf "$tmp/$asset" -C "$tmp"
mkdir -p "$INSTALL_DIR"
mv -f "$tmp/ivonar" "$INSTALL_DIR/ivonar"
chmod +x "$INSTALL_DIR/ivonar"
if [ "$os" = "Darwin" ]; then
    xattr -d com.apple.quarantine "$INSTALL_DIR/ivonar" 2>/dev/null || true
fi
echo "Installed $INSTALL_DIR/ivonar"

if command -v uv >/dev/null 2>&1; then
    uv tool uninstall ivonar-inference >/dev/null 2>&1 && echo "Removed the old Python version of Ivonar (uv)"
fi
for python in python3 python; do
    if command -v "$python" >/dev/null 2>&1 && "$python" -m pip show ivonar-inference >/dev/null 2>&1; then
        "$python" -m pip uninstall -y ivonar-inference >/dev/null 2>&1             || "$python" -m pip uninstall -y --break-system-packages ivonar-inference >/dev/null 2>&1 || true
        echo "Removed the old Python version of Ivonar ($python)"
    fi
done

case "${SHELL:-}" in
    */zsh) profile="$HOME/.zshrc" ;;
    */bash) if [ "$os" = "Darwin" ]; then profile="$HOME/.bash_profile"; else profile="$HOME/.bashrc"; fi ;;
    */fish) profile="$HOME/.config/fish/config.fish" ;;
    *) profile="$HOME/.profile" ;;
esac
if ! grep -qs "$INSTALL_DIR" "$profile"; then
    mkdir -p "$(dirname "$profile")"
    if [ "${profile##*.}" = "fish" ]; then
        echo "fish_add_path --prepend \"$INSTALL_DIR\"" >> "$profile"
    else
        echo "export PATH=\"$INSTALL_DIR:\$PATH\"" >> "$profile"
    fi
    echo "Added $INSTALL_DIR to your PATH in $profile (new terminals pick it up)"
fi
PATH="$INSTALL_DIR:$PATH"
export PATH

echo "Downloading Ivonar Mini (about 550 MB)"
"$INSTALL_DIR/ivonar" pull || echo "The download did not finish; run 'ivonar pull' again later."

echo "Starting Ivonar; next time run: ivonar serve"
rm -rf "$tmp"
exec "$INSTALL_DIR/ivonar" serve "$@"
