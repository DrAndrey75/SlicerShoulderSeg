set(MODULE_NAME Consensus)

set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  shoulderseg/__init__.py
  shoulderseg/ShoulderSegSubjectHierarchyPlugin.py
  shoulderseg/runtime.py
  )

set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  )

slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

if(BUILD_TESTING)
  slicer_add_python_unittest(SCRIPT ${MODULE_NAME}.py)
endif()
