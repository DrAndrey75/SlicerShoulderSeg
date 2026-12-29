cmake_minimum_required(VERSION 3.16.3...3.22.6 FATAL_ERROR)

project(SlicerShoulderSeg)

#-----------------------------------------------------------------------------
# Extension meta-information
# Homepage and icon URLs are placeholders until the public repository is published.
set(EXTENSION_HOMEPAGE "https://github.com/Slicer/SlicerShoulderSeg")
set(EXTENSION_CATEGORY "Segmentation.Shoulder MRI")
set(EXTENSION_CONTRIBUTORS "Andrey Zhilyakov (orthopaedic surgeon) and project colleagues")
set(EXTENSION_DESCRIPTION "Shoulder MRI consensus pre-labelling (shoulder_master_v1, labels 0..20), protocol v3.1 rule checks, stage-3 refinement, and MONAI Label exchange. Outputs are AI pre-labels and require expert review.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/Slicer/SlicerShoulderSeg/main/SlicerShoulderSeg.png")
set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/Slicer/SlicerShoulderSeg/main/Resources/Screenshots/consensus_placeholder.png https://raw.githubusercontent.com/Slicer/SlicerShoulderSeg/main/Resources/Screenshots/protocol_placeholder.png")
set(EXTENSION_DEPENDS "NA")
set(EXTENSION_LICENSE "Apache-2.0")
set(EXTENSION_README_FILE ${CMAKE_CURRENT_SOURCE_DIR}/README.md)
set(EXTENSION_STATUS "Beta")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Shared library and protocol resources (scripted; installed next to the modules)
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/ShoulderSegLib
  DESTINATION ${Slicer_INSTALL_QTSCRIPTEDMODULES_LIB_DIR}
  FILES_MATCHING
    PATTERN "*.py"
    PATTERN "*.json"
    PATTERN "*.yaml"
    PATTERN "*.md"
    PATTERN "__pycache__" EXCLUDE
)
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/Resources
  DESTINATION ${Slicer_INSTALL_QTSCRIPTEDMODULES_LIB_DIR}/SlicerShoulderSegResources
)
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/orchestrator
  DESTINATION ${Slicer_INSTALL_QTSCRIPTEDMODULES_LIB_DIR}/SlicerShoulderSegResources
  FILES_MATCHING PATTERN "*.py"
)

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(Consensus)
add_subdirectory(ShoulderProtocol)
add_subdirectory(ShoulderRefine)
add_subdirectory(MONAILabelExchange)
add_subdirectory(ModelInstaller)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
