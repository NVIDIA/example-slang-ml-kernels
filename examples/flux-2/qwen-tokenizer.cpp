// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "qwen-tokenizer.h"

#include "core/slang-char-encode.h"
#include "core/slang-io.h"
#include "json.h"

#include <cctype>
#include <climits>
#include <cstdlib>

using namespace mlkl;
// ============================================================================
// UTF-8 / Unicode Helpers
// ============================================================================

static List<Char32> utf8ToCodepoints(const String& str)
{
    List<Char32> codepoints;
    Index pos = 0;
    while (pos < str.getLength())
    {
        Char32 cp = getUnicodePointFromUTF8(
            [&]() -> Byte
            {
                if (pos < str.getLength())
                    return (Byte)str[pos++];
                return 0;
            });
        if (cp == 0 && pos < str.getLength())
            continue; // Skip invalid
        if (cp != 0)
            codepoints.add(cp);
    }
    return codepoints;
}

static String codepointsToUtf8(const List<Char32>& codepoints)
{
    StringBuilder sb;
    for (Index i = 0; i < codepoints.getCount(); i++)
    {
        char buf[6];
        int len = encodeUnicodePointToUTF8(codepoints[i], buf);
        for (int j = 0; j < len; j++)
            sb.appendChar(buf[j]);
    }
    return sb.produceString();
}

static bool isUnicodeLetter(Char32 cp)
{
    if (cp >= 'a' && cp <= 'z')
        return true;
    if (cp >= 'A' && cp <= 'Z')
        return true;
    if (cp >= 0x00C0 && cp <= 0x00FF)
        return true;
    if (cp >= 0x0100 && cp <= 0x017F)
        return true;
    if (cp >= 0x0180 && cp <= 0x024F)
        return true;
    if (cp >= 0x0370 && cp <= 0x03FF)
        return true;
    if (cp >= 0x0400 && cp <= 0x04FF)
        return true;
    if (cp >= 0x4E00 && cp <= 0x9FFF)
        return true;
    if (cp >= 0x3040 && cp <= 0x309F)
        return true;
    if (cp >= 0x30A0 && cp <= 0x30FF)
        return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF)
        return true;
    if (cp >= 0x3400 && cp <= 0x4DBF)
        return true;
    if (cp >= 0xF900 && cp <= 0xFAFF)
        return true;
    return false;
}

static bool isUnicodeDigit(Char32 cp)
{
    return (cp >= '0' && cp <= '9');
}

static bool isUnicodeWhitespace(Char32 cp)
{
    return (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r');
}

// ============================================================================
// JSON Helpers
// ============================================================================

static JSONValue findObjectValue(JSONContainer* container, JSONValue objectValue, const char* key)
{
    if (objectValue.getKind() != JSONValue::Kind::Object)
        return JSONValue::makeInvalid();
    UnownedStringSlice keySlice(key);
    for (const auto& kv : container->getObject(objectValue))
    {
        if (container->getStringFromKey(kv.key) == keySlice)
            return kv.value;
    }
    return JSONValue::makeInvalid();
}

static bool getObjectString(
    JSONContainer* container,
    JSONValue objectValue,
    const char* key,
    String& out)
{
    JSONValue v = findObjectValue(container, objectValue, key);
    if (!v.isValid())
        return false;
    out = String(container->getString(v));
    return true;
}

static bool getObjectBool(
    JSONContainer* container,
    JSONValue objectValue,
    const char* key,
    bool& out)
{
    JSONValue v = findObjectValue(container, objectValue, key);
    if (!v.isValid())
        return false;
    out = container->asBool(v);
    return true;
}

static bool getObjectInt(JSONContainer* container, JSONValue objectValue, const char* key, int& out)
{
    JSONValue v = findObjectValue(container, objectValue, key);
    if (!v.isValid())
        return false;
    out = (int)container->asInteger(v);
    return true;
}

// ============================================================================
// Byte-to-Unicode Mapping
// ============================================================================

void QwenTokenizer::initByteToUnicode()
{
    unicodeToByte.clear();

    List<int> bs;
    for (int i = 33; i <= 126; i++)
        bs.add(i);
    for (int i = 161; i <= 172; i++)
        bs.add(i);
    for (int i = 174; i <= 255; i++)
        bs.add(i);

    List<int> cs;
    for (Index i = 0; i < bs.getCount(); i++)
        cs.add(bs[i]);

    int n = 0;
    for (int b = 0; b < 256; b++)
    {
        bool found = false;
        for (Index i = 0; i < bs.getCount(); i++)
        {
            if (bs[i] == b)
            {
                found = true;
                break;
            }
        }
        if (!found)
        {
            bs.add(b);
            cs.add(256 + n);
            n++;
        }
    }

    for (int b = 0; b < 256; b++)
        byteToUnicode[b] = 0;

    for (Index i = 0; i < bs.getCount(); i++)
    {
        byteToUnicode[bs[i]] = cs[i];
        unicodeToByte[cs[i]] = bs[i];
    }
}

String QwenTokenizer::bytesToBpeString(const String& bytes) const
{
    StringBuilder sb;
    for (Index i = 0; i < bytes.getLength(); i++)
    {
        unsigned char b = bytes[i];
        int cp = byteToUnicode[b];
        appendCodepoint(sb, cp);
    }
    return sb.produceString();
}

String QwenTokenizer::bpeStringToBytes(const String& bpeStr) const
{
    StringBuilder sb;
    const char* str = bpeStr.getBuffer();
    Index pos = 0;
    Index len = bpeStr.getLength();

    while (pos < len)
    {
        int cp = nextCodepoint(str, pos, len);
        if (cp < 0)
            continue;
        const int* bytePtr = unicodeToByte.tryGetValue(cp);
        if (bytePtr)
            sb.appendChar((char)*bytePtr);
    }
    return sb.produceString();
}

void QwenTokenizer::appendCodepoint(StringBuilder& sb, int cp)
{
    char buf[6];
    int len = encodeUnicodePointToUTF8(Char32(cp), buf);
    for (int i = 0; i < len; i++)
        sb.appendChar(buf[i]);
}

int QwenTokenizer::nextCodepoint(const char* str, Index& pos, Index len)
{
    if (pos >= len)
        return -1;
    Index startPos = pos;
    Char32 cp = getUnicodePointFromUTF8(
        [&]() -> Byte
        {
            if (pos < len)
                return (Byte)str[pos++];
            return 0;
        });
    if (pos == startPos)
    {
        pos++;
        return -1;
    }
    return (int)cp;
}

// ============================================================================
// Loading tokenizer.json + tokenizer_config.json
// ============================================================================

SlangResult QwenTokenizer::load(const String& tokenizerJsonPath, const String& tokenizerConfigPath)
{
    initByteToUnicode();
    vocab.clear();
    idToToken.clear();
    bpeMerges.clear();
    bpeCache.clear();
    specialTokenToId.clear();
    specialTokensSorted.clear();
    bosToken = String();
    eosToken = String();
    padToken = String();
    continuingSubwordPrefix = String();
    endOfWordSuffix = String();
    byteFallback = false;

    // Load tokenizer.json
    String tokenizerJson;
    SLANG_RETURN_ON_FAIL(File::readAllText(tokenizerJsonPath, tokenizerJson));
    auto parsed = parseJson(tokenizerJson.getUnownedSlice());
    if (!parsed || parsed->rootValue.getKind() != JSONValue::Kind::Object)
        return SLANG_FAIL;

    JSONContainer* container = parsed->container.get();
    JSONValue root = parsed->rootValue;

    // model
    JSONValue modelValue = findObjectValue(container, root, "model");
    if (!modelValue.isValid())
        return SLANG_FAIL;

    String modelType;
    if (!getObjectString(container, modelValue, "type", modelType) ||
        !modelType.getUnownedSlice().caseInsensitiveEquals(toSlice("BPE")))
    {
        return SLANG_FAIL;
    }

    // BPE config fields
    getObjectString(container, modelValue, "continuing_subword_prefix", continuingSubwordPrefix);
    getObjectString(container, modelValue, "end_of_word_suffix", endOfWordSuffix);
    getObjectBool(container, modelValue, "byte_fallback", byteFallback);

    // added_tokens (tokenizer.json)
    JSONValue addedTokensRoot = findObjectValue(container, root, "added_tokens");
    if (addedTokensRoot.isValid() && addedTokensRoot.getKind() == JSONValue::Kind::Array)
    {
        for (const auto& v : container->getArray(addedTokensRoot))
        {
            if (v.getKind() != JSONValue::Kind::Object)
                continue;
            String content;
            int id = -1;
            for (const auto& kv : container->getObject(v))
            {
                UnownedStringSlice key = container->getStringFromKey(kv.key);
                if (key == toSlice("content"))
                    content = String(container->getString(kv.value));
                else if (key == toSlice("id"))
                    id = (int)container->asInteger(kv.value);
            }
            if (content.getLength() > 0 && id >= 0)
            {
                specialTokenToId[content] = id;
            }
        }
    }

    // vocab
    JSONValue vocabValue = findObjectValue(container, modelValue, "vocab");
    if (!vocabValue.isValid() || vocabValue.getKind() != JSONValue::Kind::Object)
        return SLANG_FAIL;

    int maxId = -1;
    for (const auto& kv : container->getObject(vocabValue))
    {
        String token = String(container->getStringFromKey(kv.key));
        int id = (int)container->asInteger(kv.value);
        vocab[token] = id;
        if (id > maxId)
            maxId = id;
    }
    idToToken.setCount(maxId + 1);
    for (const auto& kv : vocab)
    {
        idToToken[kv.second] = kv.first;
    }

    // merges
    JSONValue mergesValue = findObjectValue(container, modelValue, "merges");
    if (!mergesValue.isValid() || mergesValue.getKind() != JSONValue::Kind::Array)
        return SLANG_FAIL;
    int rank = 0;
    for (const auto& v : container->getArray(mergesValue))
    {
        String merge;
        if (v.getKind() == JSONValue::Kind::Array)
        {
            auto pair = container->getArray(v);
            if (pair.getCount() == 2)
            {
                String a = String(container->getString(pair[0]));
                String b = String(container->getString(pair[1]));
                merge = a + " " + b;
            }
        }
        else if (v.getKind() == JSONValue::Kind::String)
        {
            merge = String(container->getString(v));
        }

        if (merge.getLength() > 0)
        {
            bpeMerges[merge] = rank++;
        }
    }

    // Load tokenizer_config.json for special tokens
    String tokenizerConfig;
    SLANG_RETURN_ON_FAIL(File::readAllText(tokenizerConfigPath, tokenizerConfig));
    auto parsedConfig = parseJson(tokenizerConfig.getUnownedSlice());
    if (parsedConfig && parsedConfig->rootValue.getKind() == JSONValue::Kind::Object)
    {
        JSONContainer* cfg = parsedConfig->container.get();
        JSONValue cfgRoot = parsedConfig->rootValue;

        String bosTokenStr;
        if (getObjectString(cfg, cfgRoot, "bos_token", bosTokenStr))
            bosToken = bosTokenStr;
        String eosTokenStr;
        if (getObjectString(cfg, cfgRoot, "eos_token", eosTokenStr))
            eosToken = eosTokenStr;
        String padTokenStr;
        if (getObjectString(cfg, cfgRoot, "pad_token", padTokenStr))
            padToken = padTokenStr;

        JSONValue addedTokens = findObjectValue(cfg, cfgRoot, "added_tokens_decoder");
        if (addedTokens.isValid() && addedTokens.getKind() == JSONValue::Kind::Object)
        {
            for (const auto& kv : cfg->getObject(addedTokens))
            {
                // Key is stringified id; parse it
                UnownedStringSlice keyStr = cfg->getStringFromKey(kv.key);
                String keyStrString(keyStr);
                int id = atoi(keyStrString.getBuffer());
                if (id < 0)
                    continue;

                JSONValue entry = kv.value;
                String content;
                if (getObjectString(cfg, entry, "content", content))
                {
                    specialTokenToId[content] = id;
                }
            }
        }
    }

    // Build sorted special token list (longest first)
    for (const auto& kv : specialTokenToId)
        specialTokensSorted.add(kv.first);
    specialTokensSorted.sort([](const String& a, const String& b)
                             { return a.getLength() > b.getLength(); });

    printf(
        "Loaded Qwen tokenizer: %d vocab entries, %d merges, %d special tokens\n",
        (int)vocab.getCount(),
        (int)bpeMerges.getCount(),
        (int)specialTokenToId.getCount());
    return SLANG_OK;
}

// ============================================================================
// Pre-tokenization
// ============================================================================

bool QwenTokenizer::tryMatchSpecialToken(const String& text, Index& pos, String& outToken) const
{
    if (specialTokensSorted.getCount() == 0)
        return false;
    for (const auto& tok : specialTokensSorted)
    {
        Index len = tok.getLength();
        if (pos + len <= text.getLength())
        {
            UnownedStringSlice slice = text.getUnownedSlice().subString(pos, len);
            if (slice == tok.getUnownedSlice())
            {
                outToken = tok;
                pos += len;
                return true;
            }
        }
    }
    return false;
}

List<String> QwenTokenizer::preTokenize(const String& text) const
{
    List<String> tokens;
    List<Char32> codepoints = utf8ToCodepoints(text);
    Index pos = 0;
    Index len = codepoints.getCount();

    while (pos < len)
    {
        // Try special tokens on original string (ASCII tokens)
        if (codepoints[pos] == '<')
        {
            // Build a lookahead window and test special tokens
            List<Char32> lookahead;
            for (Index i = pos; i < len && lookahead.getCount() < 32; i++)
                lookahead.add(codepoints[i]);
            String lookaheadStr = codepointsToUtf8(lookahead);
            Index bytePos = 0;
            String special;
            if (tryMatchSpecialToken(lookaheadStr, bytePos, special))
            {
                tokens.add(special);
                pos += special.getLength();
                continue;
            }
        }

        // Whitespace
        // Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (codepoints[pos] == '\'' && pos + 1 < len)
        {
            Char32 n1 = codepoints[pos + 1];
            Char32 n1Lower = (n1 >= 'A' && n1 <= 'Z') ? (n1 - 'A' + 'a') : n1;
            if (n1Lower == 's' || n1Lower == 't' || n1Lower == 'm' || n1Lower == 'd')
            {
                List<Char32> contraction = {'\'', n1};
                tokens.add(codepointsToUtf8(contraction));
                pos += 2;
                continue;
            }
            if (pos + 2 < len)
            {
                Char32 n2 = codepoints[pos + 2];
                Char32 n2Lower = (n2 >= 'A' && n2 <= 'Z') ? (n2 - 'A' + 'a') : n2;
                if ((n1Lower == 'r' && n2Lower == 'e') || (n1Lower == 'v' && n2Lower == 'e') ||
                    (n1Lower == 'l' && n2Lower == 'l'))
                {
                    List<Char32> contraction = {'\'', n1, n2};
                    tokens.add(codepointsToUtf8(contraction));
                    pos += 3;
                    continue;
                }
            }
        }

        Char32 cp = codepoints[pos];

        // [^\\r\\n\\p{L}\\p{N}]?\\p{L}+
        if (isUnicodeLetter(cp) ||
            (!isUnicodeLetter(cp) && !isUnicodeDigit(cp) && cp != '\r' && cp != '\n' &&
             pos + 1 < len && isUnicodeLetter(codepoints[pos + 1])))
        {
            List<Char32> word;
            if (!isUnicodeLetter(cp))
            {
                word.add(cp);
                pos++;
            }
            while (pos < len && isUnicodeLetter(codepoints[pos]))
            {
                word.add(codepoints[pos]);
                pos++;
            }
            tokens.add(codepointsToUtf8(word));
            continue;
        }

        // \\p{N}
        if (isUnicodeDigit(cp))
        {
            List<Char32> digit;
            digit.add(cp);
            tokens.add(codepointsToUtf8(digit));
            pos++;
            continue;
        }

        //  ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*
        auto isPunct = [&](Char32 c)
        { return !isUnicodeWhitespace(c) && !isUnicodeLetter(c) && !isUnicodeDigit(c); };
        if (isPunct(cp) || (cp == ' ' && pos + 1 < len && isPunct(codepoints[pos + 1])))
        {
            List<Char32> punct;
            if (cp == ' ' && pos + 1 < len && isPunct(codepoints[pos + 1]))
            {
                punct.add(cp);
                pos++;
            }
            while (pos < len && isPunct(codepoints[pos]))
            {
                Char32 c = codepoints[pos];
                if (c == '<')
                {
                    // Stop before a special token so it can be matched separately.
                    List<Char32> lookahead;
                    for (Index i = pos; i < len && lookahead.getCount() < 32; i++)
                        lookahead.add(codepoints[i]);
                    String lookaheadStr = codepointsToUtf8(lookahead);
                    Index bytePos = 0;
                    String special;
                    if (tryMatchSpecialToken(lookaheadStr, bytePos, special))
                        break;
                }
                punct.add(c);
                pos++;
            }
            while (pos < len && (codepoints[pos] == '\r' || codepoints[pos] == '\n'))
            {
                punct.add(codepoints[pos]);
                pos++;
            }
            tokens.add(codepointsToUtf8(punct));
            continue;
        }

        // \\s*[\\r\\n]+
        if (isUnicodeWhitespace(cp))
        {
            Index tmp = pos;
            while (tmp < len && isUnicodeWhitespace(codepoints[tmp]) && codepoints[tmp] != '\r' &&
                   codepoints[tmp] != '\n')
            {
                tmp++;
            }
            if (tmp < len && (codepoints[tmp] == '\r' || codepoints[tmp] == '\n'))
            {
                List<Char32> ws;
                while (pos < len && isUnicodeWhitespace(codepoints[pos]) &&
                       codepoints[pos] != '\r' && codepoints[pos] != '\n')
                {
                    ws.add(codepoints[pos]);
                    pos++;
                }
                while (pos < len && (codepoints[pos] == '\r' || codepoints[pos] == '\n'))
                {
                    ws.add(codepoints[pos]);
                    pos++;
                }
                tokens.add(codepointsToUtf8(ws));
                continue;
            }
        }

        // \\s+(?!\\S) or \\s+
        if (isUnicodeWhitespace(cp))
        {
            Index runStart = pos;
            while (pos < len && isUnicodeWhitespace(codepoints[pos]))
                pos++;
            Index runLen = pos - runStart;

            Index takeLen = runLen;
            if (pos < len)
            {
                // There is a non-space after the whitespace run.
                // To emulate \\s+(?!\\S), leave one whitespace for the next token.
                if (runLen >= 2)
                    takeLen = runLen - 1;
                else
                    takeLen = 1;
            }

            List<Char32> ws;
            for (Index i = 0; i < takeLen; i++)
                ws.add(codepoints[runStart + i]);
            tokens.add(codepointsToUtf8(ws));

            // Rewind pos if we left one whitespace behind.
            pos = runStart + takeLen;
            continue;
        }

        // Fallback: single character
        {
            List<Char32> single;
            single.add(cp);
            tokens.add(codepointsToUtf8(single));
            pos++;
        }
    }

    return tokens;
}

// ============================================================================
// BPE
// ============================================================================

int QwenTokenizer::getMergeRank(const String& pair) const
{
    const int* rank = bpeMerges.tryGetValue(pair);
    if (rank)
        return *rank;
    return INT_MAX;
}

List<String> QwenTokenizer::bpe(const String& token) const
{
    List<String>* cached = bpeCache.tryGetValue(token);
    if (cached)
        return *cached;

    String bpeToken = bytesToBpeString(token);
    if (bpeToken.getLength() == 0)
        return List<String>();

    List<String> word;
    const char* str = bpeToken.getBuffer();
    Index pos = 0;
    Index len = bpeToken.getLength();
    while (pos < len)
    {
        Index startPos = pos;
        nextCodepoint(str, pos, len);
        word.add(bpeToken.subString(startPos, pos - startPos));
    }

    if (word.getCount() > 0 && endOfWordSuffix.getLength() > 0)
    {
        word[word.getCount() - 1] = word[word.getCount() - 1] + endOfWordSuffix;
    }

    while (word.getCount() > 1)
    {
        int bestRank = INT_MAX;
        Index bestIdx = 0;
        for (Index i = 0; i < word.getCount() - 1; i++)
        {
            String pair = word[i] + " " + word[i + 1];
            int rank = getMergeRank(pair);
            if (rank < bestRank)
            {
                bestRank = rank;
                bestIdx = i;
            }
        }

        if (bestRank == INT_MAX)
            break;

        String merged = word[bestIdx] + word[bestIdx + 1];
        List<String> newWord;
        for (Index i = 0; i < word.getCount(); i++)
        {
            if (i == bestIdx)
            {
                newWord.add(merged);
                i++;
            }
            else
            {
                newWord.add(word[i]);
            }
        }
        word = newWord;
    }

    if (continuingSubwordPrefix.getLength() > 0 && word.getCount() > 1)
    {
        for (Index i = 1; i < word.getCount(); i++)
            word[i] = continuingSubwordPrefix + word[i];
    }

    bpeCache[token] = word;
    return word;
}

// ============================================================================
// Encoding / Decoding
// ============================================================================

List<int> QwenTokenizer::encode(const String& text, bool addSpecialTokens, int maxLength) const
{
    List<int> tokenIds;

    if (addSpecialTokens && bosToken.getLength() > 0)
    {
        const int* id = specialTokenToId.tryGetValue(bosToken);
        if (id)
            tokenIds.add(*id);
    }

    List<String> preTokens = preTokenize(text);
    for (Index j = 0; j < preTokens.getCount(); j++)
    {
        const String& tok = preTokens[j];
        const int* specialId = specialTokenToId.tryGetValue(tok);
        if (specialId)
        {
            tokenIds.add(*specialId);
            continue;
        }

        List<String> bpeTokens = bpe(tok);
        for (Index k = 0; k < bpeTokens.getCount(); k++)
        {
            const int* id = vocab.tryGetValue(bpeTokens[k]);
            if (id)
            {
                tokenIds.add(*id);
            }
            else if (byteFallback)
            {
                // Byte fallback (best-effort): encode bytes of token
                for (Index c = 0; c < bpeTokens[k].getLength(); c++)
                {
                    unsigned char b = (unsigned char)bpeTokens[k][c];
                    StringBuilder byteTokSb;
                    appendCodepoint(byteTokSb, byteToUnicode[b]);
                    String byteTok = byteTokSb.produceString();
                    const int* byteId = vocab.tryGetValue(byteTok);
                    if (byteId)
                        tokenIds.add(*byteId);
                }
            }

            if (maxLength > 0 && tokenIds.getCount() >= maxLength)
                break;
        }
        if (maxLength > 0 && tokenIds.getCount() >= maxLength)
            break;
    }

    if (addSpecialTokens && eosToken.getLength() > 0)
    {
        const int* id = specialTokenToId.tryGetValue(eosToken);
        if (id)
            tokenIds.add(*id);
    }

    if (maxLength > 0 && tokenIds.getCount() > maxLength)
    {
        tokenIds.setCount(maxLength);
    }

    return tokenIds;
}

String QwenTokenizer::decode(const List<int>& tokenIds) const
{
    StringBuilder sb;
    for (Index i = 0; i < tokenIds.getCount(); i++)
    {
        int id = tokenIds[i];
        if (id >= 0 && id < idToToken.getCount())
        {
            String token = idToToken[id];
            sb.append(token);
        }
    }

    String bpeStr = sb.produceString();
    return bpeStringToBytes(bpeStr);
}

int QwenTokenizer::getTokenId(const String& token) const
{
    const int* id = vocab.tryGetValue(token);
    if (id)
        return *id;
    return -1;
}

String QwenTokenizer::getToken(int tokenId) const
{
    if (tokenId >= 0 && tokenId < idToToken.getCount())
        return idToToken[tokenId];
    return String();
}

// ============================================================================
// Chat Template Formatting
// ============================================================================

String QwenTokenizer::formatChat(const List<ChatMessage>& messages, bool addGenerationPrompt) const
{
    StringBuilder sb;
    for (Index i = 0; i < messages.getCount(); i++)
    {
        const auto& msg = messages[i];
        sb << "<|im_start|>" << msg.role << "\n" << msg.content << "<|im_end|>\n";
    }
    if (addGenerationPrompt)
    {
        sb << "<|im_start|>assistant\n";
    }
    return sb.produceString();
}
