cmake_minimum_required(VERSION 3.20)
project(DeepTalkFace LANGUAGES C CXX)
if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "Configure with emcmake cmake")
endif()
add_subdirectory("${INSPIREFACE_SOURCE}" sdk EXCLUDE_FROM_ALL)
add_executable(inspireface bridge.cpp)
target_include_directories(inspireface PRIVATE "${INSPIREFACE_SOURCE}/cpp/inspireface/c_api" "${INSPIREFACE_SOURCE}/cpp/inspireface/include/inspireface")
target_link_libraries(inspireface PRIVATE InspireFace)
set_target_properties(inspireface PROPERTIES SUFFIX ".mjs")
target_link_options(inspireface PRIVATE --no-entry -sMODULARIZE=1 -sEXPORT_ES6=1
  -sENVIRONMENT=worker -sALLOW_MEMORY_GROWTH=1 -sFORCE_FILESYSTEM=1
  "-sEXPORTED_RUNTIME_METHODS=FS,HEAPU8,HEAP32,HEAPF32")
