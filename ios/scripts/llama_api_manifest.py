#!/usr/bin/env python3
"""The public API of a llama.h, for ios/vendor/llama-api-<ref>.json.

    python ios/scripts/llama_api_manifest.py llama.cpp/include/llama.h b12774 > ios/vendor/llama-api-b12774.json

Run it on an unpatched header at the ref build_llama_xcframework.sh pins;
tests/ios/test_ios_llama_link.py checks LlamaRunner.swift against the result.
"""
import json
import re
import sys

header, ref = sys.argv[1], sys.argv[2]
raw = open(header, encoding="utf-8").read()
defines = re.findall(r"^\s*#\s*define\s+(LLAMA_[A-Z0-9_]+)", raw, flags=re.M)
text = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
text = re.sub(r"//[^\n]*", "", text)
# Deprecated declarations still exist (and link): listed with the rest, and
# again on their own, so a caller can be told it is using one.
deprecated_decls = " ".join(re.findall(r"DEPRECATED\s*\(\s*LLAMA_API[^;]*;", text, flags=re.S))
deprecated = sorted(set(re.findall(r"\b(llama_[A-Za-z0-9_]+)\s*\(", deprecated_decls)))
decls = " ".join(re.findall(r"LLAMA_API[^;]*;", text, flags=re.S))
funcs = sorted(set(re.findall(r"\b(llama_[A-Za-z0-9_]+)\s*\(", decls)))
enum_bodies = " ".join(re.findall(r"enum\s+\w*\s*\{([^}]*)\}", text, flags=re.S))
enums = set(re.findall(r"\b(LLAMA_[A-Z0-9_]+)\b", enum_bodies)) | set(defines)
structs = sorted(set(re.findall(r"\bstruct\s+(llama_[A-Za-z0-9_]+)", text)))
print(json.dumps({"source": f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{ref}/include/llama.h",
                  "llama_ref": ref, "functions": funcs, "deprecated_functions": deprecated,
                  "enum_constants": sorted(enums), "structs": structs}, indent=1))
