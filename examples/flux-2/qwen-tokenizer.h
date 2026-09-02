// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "core/slang-basic.h"
#include "core/slang-string-util.h"

using namespace Slang;

// ============================================================================
// Qwen3 (Qwen2TokenizerFast-compatible) Tokenizer
// ============================================================================
//
// Implements byte-level BPE using tokenizer.json and tokenizer_config.json.
// Uses Qwen-style chat formatting when requested.
//

class QwenTokenizer : public RefObject
{
public:
    struct ChatMessage
    {
        String role;
        String content;
    };

    QwenTokenizer() = default;

    // Load tokenizer.json (BPE model) and tokenizer_config.json (special tokens)
    SlangResult load(const String& tokenizerJsonPath, const String& tokenizerConfigPath);

    // Encode raw text to token IDs.
    // If addSpecialTokens is true, bos/eos are added when available.
    List<int> encode(const String& text, bool addSpecialTokens = false, int maxLength = -1) const;

    // Decode token IDs back to text (best-effort).
    String decode(const List<int>& tokenIds) const;

    // Format chat messages (Qwen style) into a prompt string.
    String formatChat(const List<ChatMessage>& messages, bool addGenerationPrompt) const;

    // Accessors
    bool isLoaded() const { return vocab.getCount() > 0; }
    int getTokenId(const String& token) const;
    String getToken(int tokenId) const;

private:
    // Vocabulary: token string -> token ID
    Dictionary<String, int> vocab;
    // Reverse vocab: token ID -> token string
    List<String> idToToken;
    // BPE merges: "token1 token2" -> rank
    Dictionary<String, int> bpeMerges;
    // Cache for BPE results
    mutable Dictionary<String, List<String>> bpeCache;

    // Byte-to-unicode mapping for byte-level BPE
    int byteToUnicode[256];
    Dictionary<int, int> unicodeToByte;

    // Special tokens
    Dictionary<String, int> specialTokenToId;
    List<String> specialTokensSorted;
    String bosToken;
    String eosToken;
    String padToken;

    // BPE config
    String continuingSubwordPrefix;
    String endOfWordSuffix;
    bool byteFallback = false;

private:
    void initByteToUnicode();
    String bytesToBpeString(const String& bytes) const;
    String bpeStringToBytes(const String& bpeStr) const;

    // Pre-tokenization (GPT-2 style byte-level regex equivalent)
    List<String> preTokenize(const String& text) const;
    bool tryMatchSpecialToken(const String& text, Index& pos, String& outToken) const;

    // Apply BPE to a token
    List<String> bpe(const String& token) const;
    int getMergeRank(const String& pair) const;

    // Helpers for UTF-8
    static void appendCodepoint(StringBuilder& sb, int cp);
    static int nextCodepoint(const char* str, Index& pos, Index len);
};
