if (NOT DEFINED SRC_DIR OR NOT DEFINED DST_DIR)
    message(FATAL_ERROR "CopySlangFiles.cmake requires SRC_DIR and DST_DIR")
endif()

file(GLOB_RECURSE SLANG_FILES "${SRC_DIR}/*.slang")

foreach(SLANG_FILE IN LISTS SLANG_FILES)
    get_filename_component(SLANG_NAME "${SLANG_FILE}" NAME)
    set(DEST_FILE "${DST_DIR}/${SLANG_NAME}")
    file(COPY_FILE "${SLANG_FILE}" "${DEST_FILE}")
endforeach()
