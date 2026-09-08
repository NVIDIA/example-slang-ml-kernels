// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "safetensors-reader.h"

#include "core/slang-io.h"
#include "half.h"
#include "inference-context.h"
#include "json.h"

namespace mlkl
{

static bool checkedAddSize(size_t a, size_t b, size_t& out)
{
    if (a > (size_t)-1 - b)
        return false;
    out = a + b;
    return true;
}

static bool checkedMulSize(size_t a, size_t b, size_t& out)
{
    if (a != 0 && b > (size_t)-1 / a)
        return false;
    out = a * b;
    return true;
}

static bool canCastToSize(int64_t value)
{
    return value >= 0 && uint64_t(value) <= uint64_t((size_t)-1);
}

// Convert SafeTensors dtype string to ElementType
static bool parseElementType(UnownedStringSlice dtypeStr, ElementType& outType)
{
    if (dtypeStr == toSlice("F32"))
    {
        outType = ElementType::Float32;
        return true;
    }
    else if (dtypeStr == toSlice("F16"))
    {
        outType = ElementType::Float16;
        return true;
    }
    else if (dtypeStr == toSlice("BF16"))
    {
        outType = ElementType::BFloat16;
        return true;
    }
    else if (dtypeStr == toSlice("I8"))
    {
        outType = ElementType::Int8;
        return true;
    }
    else if (dtypeStr == toSlice("I16"))
    {
        outType = ElementType::Int16;
        return true;
    }
    else if (dtypeStr == toSlice("I32"))
    {
        outType = ElementType::Int32;
        return true;
    }
    else if (dtypeStr == toSlice("I64"))
    {
        return false;
    }
    else if (dtypeStr == toSlice("U8"))
    {
        outType = ElementType::UInt8;
        return true;
    }
    else if (dtypeStr == toSlice("U16"))
    {
        outType = ElementType::UInt16;
        return true;
    }
    else if (dtypeStr == toSlice("U32"))
    {
        outType = ElementType::UInt32;
        return true;
    }
    else if (dtypeStr == toSlice("U64"))
    {
        return false;
    }
    else if (dtypeStr == toSlice("BOOL"))
    {
        return false;
    }
    else if (dtypeStr == toSlice("F8_E4M3"))
    {
        outType = ElementType::FloatE4M3;
        return true;
    }
    else if (dtypeStr == toSlice("F8_E5M2"))
    {
        outType = ElementType::FloatE5M2;
        return true;
    }
    return false;
}

// Convert a single element from source type to float
static float elementToFloat(const void* src, ElementType srcType)
{
    switch (srcType)
    {
    case ElementType::Float32:
        return *reinterpret_cast<const float*>(src);
    case ElementType::Float16:
        return halfToFloat(*reinterpret_cast<const uint16_t*>(src));
    case ElementType::BFloat16:
        return bfloat16ToFloat(*reinterpret_cast<const uint16_t*>(src));
    default:
        return 0.0f;
    }
}

// Convert a single float to target element type and write to destination
static void floatToElement(float value, void* dst, ElementType dstType)
{
    switch (dstType)
    {
    case ElementType::Float32:
        *reinterpret_cast<float*>(dst) = value;
        break;
    case ElementType::Float16:
        *reinterpret_cast<uint16_t*>(dst) = floatToHalf(value);
        break;
    case ElementType::BFloat16:
        *reinterpret_cast<uint16_t*>(dst) = floatToBFloat16(value);
        break;
    default:
        break;
    }
}

// Helper to load a single safetensors shard
static SlangResult loadShardFile(const String& path, SafeTensorShard& outShard)
{
    SLANG_RETURN_ON_FAIL(MappedFile::map(path, outShard.mappedFile));

    if (outShard.mappedFile.getSize() < 8)
    {
        return SLANG_FAIL;
    }

    const uint8_t* data = static_cast<const uint8_t*>(outShard.mappedFile.getData());

    outShard.headerSize = 0;
    for (int i = 0; i < 8; i++)
    {
        outShard.headerSize |= (size_t(data[i]) << (i * 8));
    }

    if (8 + outShard.headerSize > outShard.mappedFile.getSize())
    {
        return SLANG_FAIL;
    }

    UnownedStringSlice headerJson((const char*)(data + 8), outShard.headerSize);
    auto parsedJson = parseJson(headerJson);
    if (!parsedJson)
    {
        return SLANG_FAIL;
    }

    if (parsedJson->rootValue.getKind() != JSONValue::Kind::Object)
    {
        return SLANG_FAIL;
    }

    outShard.tensors.clear();
    auto* container = parsedJson->container.get();
    auto objects = container->getObject(parsedJson->rootValue);
    for (const auto& kv : objects)
    {
        UnownedStringSlice name = container->getStringFromKey(kv.key);
        if (name == toSlice("__metadata__"))
            continue;
        if (kv.value.getKind() != JSONValue::Kind::Object)
            continue;

        JSONValue info = kv.value;
        auto fields = container->getObject(info);

        SafeTensorInfo tensorInfo;
        bool hasDtype = false;
        bool hasShape = false;
        bool hasDataOffsets = false;
        bool unsupportedDtype = false;

        for (const auto& field : fields)
        {
            UnownedStringSlice fieldName = container->getStringFromKey(field.key);

            if (fieldName == toSlice("dtype"))
            {
                if (field.value.getKind() != JSONValue::Kind::String)
                    return SLANG_FAIL;
                UnownedStringSlice dtypeStr = container->getString(field.value);
                if (!parseElementType(dtypeStr, tensorInfo.dtype))
                {
                    // The reader doesn't support this dtype (e.g. I64/U64/BOOL/F64).
                    // Such tensors are bookkeeping metadata the compute path never
                    // consumes, so skip them instead of rejecting the whole file --
                    // matching how PyTorch/diffusers loaders ignore unused keys.
                    logInfo(
                        "warning: skipping tensor '%.*s': unsupported dtype '%.*s'\n",
                        (int)name.getLength(),
                        name.begin(),
                        (int)dtypeStr.getLength(),
                        dtypeStr.begin());
                    unsupportedDtype = true;
                    break;
                }
                hasDtype = true;
            }
            else if (fieldName == toSlice("shape"))
            {
                if (field.value.getKind() != JSONValue::Kind::Array)
                    return SLANG_FAIL;

                auto shapeArray = container->getArray(field.value);
                if (shapeArray.getCount() > 8)
                    return SLANG_FAIL;

                for (const auto& dim : shapeArray)
                {
                    if (dim.getKind() != JSONValue::Kind::Integer)
                        return SLANG_FAIL;

                    int64_t dimValue = container->asInteger(dim);
                    if (dimValue < 0 || dimValue > INT32_MAX)
                        return SLANG_FAIL;

                    tensorInfo.shape.dims[tensorInfo.shape.rank++] = (int)dimValue;
                }
                hasShape = true;
            }
            else if (fieldName == toSlice("data_offsets"))
            {
                if (field.value.getKind() != JSONValue::Kind::Array)
                    return SLANG_FAIL;

                auto offsets = container->getArray(field.value);
                if (offsets.getCount() != 2 || offsets[0].getKind() != JSONValue::Kind::Integer ||
                    offsets[1].getKind() != JSONValue::Kind::Integer)
                    return SLANG_FAIL;

                int64_t start = container->asInteger(offsets[0]);
                int64_t end = container->asInteger(offsets[1]);
                if (!canCastToSize(start) || !canCastToSize(end) || end < start)
                    return SLANG_FAIL;

                tensorInfo.dataOffset = size_t(start);
                tensorInfo.dataSize = size_t(end - start);
                hasDataOffsets = true;
            }
        }

        // Skip tensors with a dtype the reader can't represent (already logged above).
        if (unsupportedDtype)
            continue;

        if (!hasDtype || !hasShape || !hasDataOffsets)
            return SLANG_FAIL;

        size_t numElements = 0;
        size_t expectedDataSize = 0;
        size_t dataEnd = 0;
        size_t dataSectionSize = outShard.mappedFile.getSize() - 8 - outShard.headerSize;
        if (!tensorInfo.shape.tryGetElementCount(numElements) ||
            !checkedMulSize(numElements, getElementTypeSize(tensorInfo.dtype), expectedDataSize) ||
            expectedDataSize != tensorInfo.dataSize ||
            !checkedAddSize(tensorInfo.dataOffset, tensorInfo.dataSize, dataEnd) ||
            dataEnd > dataSectionSize)
        {
            return SLANG_FAIL;
        }

        outShard.tensors[String(name)] = tensorInfo;
    }

    return SLANG_OK;
}

const uint8_t* SafeTensorsReader::getDataSection(Index shardIndex) const
{
    const SafeTensorShard& shard = shards[shardIndex];
    return static_cast<const uint8_t*>(shard.mappedFile.getData()) + 8 + shard.headerSize;
}

const SafeTensorRef* SafeTensorsReader::getTensorRef(UnownedStringSlice name) const
{
    return tensors.tryGetValue(String(name));
}

SlangResult SafeTensorsReader::load(const String& path)
{
    tensors.clear();
    shards.clear();

    auto pathSlice = path.getUnownedSlice();
    bool hasWildcard = (pathSlice.indexOf('*') >= 0) || (pathSlice.indexOf('?') >= 0);

    List<String> shardPaths;

    if (hasWildcard)
    {
        String directory = Path::getParentDirectory(path);
        if (directory.getLength() == 0)
            directory = ".";
        String pattern = Path::getFileName(path);

        struct FindVisitor : public Path::Visitor
        {
            List<String> files;
            void accept(Path::Type type, const UnownedStringSlice& name) SLANG_OVERRIDE
            {
                if (type == Path::Type::File)
                    files.add(String(name));
            }
        } visitor;

        if (SLANG_FAILED(Path::find(directory, pattern.getBuffer(), &visitor)))
            return SLANG_E_NOT_FOUND;

        visitor.files.sort([](const String& a, const String& b) { return a < b; });
        for (const auto& filename : visitor.files)
        {
            shardPaths.add(Path::combine(directory, filename));
        }
    }
    else
    {
        struct FindVisitor : public Path::Visitor
        {
            List<String> files;
            void accept(Path::Type type, const UnownedStringSlice& name) SLANG_OVERRIDE
            {
                if (type == Path::Type::File)
                    files.add(String(name));
            }
        } visitor;

        if (SLANG_SUCCEEDED(Path::find(path, "*", &visitor)) && visitor.files.getCount() > 0)
        {
            visitor.files.sort([](const String& a, const String& b) { return a < b; });
            for (const auto& filename : visitor.files)
            {
                if (Path::getPathExt(filename.getUnownedSlice()) == toSlice("safetensors"))
                {
                    shardPaths.add(Path::combine(path, filename));
                }
            }
        }
        else
        {
            shardPaths.add(path);
        }
    }

    if (shardPaths.getCount() == 0)
        return SLANG_E_NOT_FOUND;

    for (Index i = 0; i < shardPaths.getCount(); i++)
    {
        SafeTensorShard shard;
        SLANG_RETURN_ON_FAIL(loadShardFile(shardPaths[i], shard));

        Index shardIndex = shards.getCount();
        shards.add(_Move(shard));

        for (const auto& kv : shards[shardIndex].tensors)
        {
            if (!tensors.containsKey(kv.first))
            {
                SafeTensorRef ref;
                ref.shardIndex = shardIndex;
                ref.info = kv.second;
                tensors[kv.first] = ref;
            }
            else
            {
                logInfo(
                    "warning: tensor '%s' found in multiple shards, keeping first\n",
                    kv.first.getBuffer());
            }
        }
    }

    return SLANG_OK;
}

bool SafeTensorsReader::hasTensor(UnownedStringSlice name) const
{
    return tensors.containsKey(String(name));
}

const SafeTensorInfo* SafeTensorsReader::getTensorInfo(UnownedStringSlice name) const
{
    const SafeTensorRef* ref = getTensorRef(name);
    if (!ref)
        return nullptr;
    return &ref->info;
}

WeightData SafeTensorsReader::getTensorData(UnownedStringSlice name) const
{
    const SafeTensorRef* ref = getTensorRef(name);
    if (!ref)
        return WeightData();
    const uint8_t* data = getDataSection(ref->shardIndex);
    return WeightData(ref->info.dtype, data + ref->info.dataOffset, ref->info.dataSize);
}

void SafeTensorsReader::getTensorNames(List<String>& outNames) const
{
    outNames.clear();
    for (const auto& kv : tensors)
    {
        outNames.add(kv.first);
    }
}

SlangResult SafeTensorsReader::readTensor(
    UnownedStringSlice name,
    ElementType targetType,
    List<uint8_t>& outData,
    ConstArrayView<int> permutation) const
{
    const SafeTensorRef* ref = getTensorRef(name);
    if (!ref)
    {
        logInfo(
            "warning: tensor '%.*s' not found in weights file\n",
            (int)name.getLength(),
            name.begin());
        return SLANG_E_NOT_FOUND;
    }
    const SafeTensorInfo* info = &ref->info;

    size_t numElements = 0;
    size_t srcElementSize = getElementTypeSize(info->dtype);
    size_t dstElementSize = getElementTypeSize(targetType);
    size_t srcByteSize = 0;
    size_t dstByteSize = 0;

    if (srcElementSize == 0 || dstElementSize == 0 ||
        !info->shape.tryGetElementCount(numElements) ||
        !checkedMulSize(numElements, srcElementSize, srcByteSize) ||
        !checkedMulSize(numElements, dstElementSize, dstByteSize) ||
        srcByteSize > info->dataSize || dstByteSize > (size_t)Slang::kMaxIndex)
    {
        return SLANG_E_INVALID_ARG;
    }

    outData.setCount((Index)dstByteSize);

    const uint8_t* src = getDataSection(ref->shardIndex) + info->dataOffset;
    uint8_t* dst = outData.getBuffer();

    // No permutation case
    if (permutation.getCount() == 0)
    {
        // Fast path: same type, just copy
        if (info->dtype == targetType)
        {
            memcpy(dst, src, srcByteSize);
            return SLANG_OK;
        }

        // Conversion path: convert through float element by element
        for (size_t i = 0; i < numElements; i++)
        {
            float value = elementToFloat(src + i * srcElementSize, info->dtype);
            floatToElement(value, dst + i * dstElementSize, targetType);
        }

        return SLANG_OK;
    }

    // Permutation case
    int rank = info->shape.getRank();
    if (permutation.getCount() != rank)
    {
        return SLANG_E_INVALID_ARG;
    }

    // Compute source strides (row-major)
    size_t srcStrides[8];
    srcStrides[rank - 1] = 1;
    for (int d = rank - 2; d >= 0; d--)
    {
        srcStrides[d] = srcStrides[d + 1] * info->shape[d + 1];
    }

    // Compute destination shape and strides after permutation
    int dstShape[8];
    size_t dstStrides[8];
    for (int d = 0; d < rank; d++)
    {
        dstShape[d] = info->shape[permutation[d]];
    }
    dstStrides[rank - 1] = 1;
    for (int d = rank - 2; d >= 0; d--)
    {
        dstStrides[d] = dstStrides[d + 1] * dstShape[d + 1];
    }

    // Iterate through all elements
    // We iterate in destination order for cache-friendly writes
    int coords[8] = {0};

    for (size_t dstIdx = 0; dstIdx < numElements; dstIdx++)
    {
        // Compute source index from destination coordinates via inverse permutation
        size_t srcIdx = 0;
        for (int d = 0; d < rank; d++)
        {
            // coords[d] is the coordinate in destination dimension d
            // This corresponds to source dimension permutation[d]
            srcIdx += coords[d] * srcStrides[permutation[d]];
        }

        if (info->dtype == targetType)
        {
            memcpy(dst + dstIdx * dstElementSize, src + srcIdx * srcElementSize, srcElementSize);
        }
        else
        {
            // Read, convert, write
            float value = elementToFloat(src + srcIdx * srcElementSize, info->dtype);
            floatToElement(value, dst + dstIdx * dstElementSize, targetType);
        }

        // Increment coordinates (like a multi-digit counter)
        for (int d = rank - 1; d >= 0; d--)
        {
            coords[d]++;
            if (coords[d] < dstShape[d])
                break;
            coords[d] = 0;
        }
    }

    return SLANG_OK;
}

SlangResult SafeTensorsReader::readTensor(
    UnownedStringSlice name,
    WeightData& outData,
    ConstArrayView<int> permutation) const
{
    const SafeTensorRef* ref = getTensorRef(name);
    if (!ref)
    {
        logInfo(
            "warning: tensor '%.*s' not found in weights file\n",
            (int)name.getLength(),
            name.begin());
        return SLANG_E_NOT_FOUND;
    }
    const SafeTensorInfo* info = &ref->info;

    if (permutation.getCount() == 0)
    {
        outData = WeightData(
            info->dtype,
            getDataSection(ref->shardIndex) + info->dataOffset,
            info->dataSize);
        return SLANG_OK;
    }

    int rank = info->shape.getRank();
    if (permutation.getCount() != rank)
        return SLANG_E_INVALID_ARG;

    size_t numElements = 0;
    size_t elemSize = getElementTypeSize(info->dtype);
    if (elemSize == 0)
        return SLANG_E_INVALID_ARG;
    size_t byteSize = 0;
    if (!info->shape.tryGetElementCount(numElements) ||
        !checkedMulSize(numElements, elemSize, byteSize) ||
        byteSize > info->dataSize || byteSize > (size_t)Slang::kMaxIndex)
    {
        return SLANG_E_INVALID_ARG;
    }

    // Compute source strides (row-major)
    size_t srcStrides[8];
    srcStrides[rank - 1] = 1;
    for (int d = rank - 2; d >= 0; d--)
        srcStrides[d] = srcStrides[d + 1] * info->shape[d + 1];

    // Compute destination shape and strides after permutation
    int dstShape[8];
    size_t dstStrides[8];
    for (int d = 0; d < rank; d++)
        dstShape[d] = info->shape[permutation[d]];
    dstStrides[rank - 1] = 1;
    for (int d = rank - 2; d >= 0; d--)
        dstStrides[d] = dstStrides[d + 1] * dstShape[d + 1];

    Slang::List<uint8_t> bytes;
    bytes.setCount((Index)byteSize);
    const uint8_t* src = getDataSection(ref->shardIndex) + info->dataOffset;
    uint8_t* dst = bytes.getBuffer();

    int coords[8] = {0};
    for (size_t dstIdx = 0; dstIdx < numElements; dstIdx++)
    {
        size_t srcIdx = 0;
        for (int d = 0; d < rank; d++)
            srcIdx += coords[d] * srcStrides[permutation[d]];

        memcpy(dst + dstIdx * elemSize, src + srcIdx * elemSize, elemSize);

        for (int d = rank - 1; d >= 0; d--)
        {
            coords[d]++;
            if (coords[d] < dstShape[d])
                break;
            coords[d] = 0;
        }
    }

    outData = WeightData::fromOwned(info->dtype, _Move(bytes));
    return SLANG_OK;
}

} // namespace mlkl
