"""Subject Hierarchy context-menu actions for SlicerShoulderSeg.

Registered at startup by the Consensus module. The plugin file path is required
by qSlicerSubjectHierarchyScriptedPlugin.setPythonSource.
"""
from __future__ import annotations

import sys
from pathlib import Path

import qt
import slicer

filePath = __file__

_HERE = Path(__file__).resolve().parent
for candidate in (_HERE.parent, _HERE.parent.parent):
    if (candidate / "ShoulderSegLib").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ShoulderSegLib.hierarchy_actions import (  # noqa: E402
    ACTION_PROTOCOL,
    ACTION_SERIES,
    ACTION_STUDY,
    actions_for_item,
)


def _item_kind(item_id):
    sh_node = slicer.mrmlScene.GetSubjectHierarchyNode()
    node = sh_node.GetItemDataNode(item_id)
    if node is not None and node.IsA("vtkMRMLScalarVolumeNode"):
        return "scalar_volume", node, 1
    if node is not None and node.IsA("vtkMRMLSegmentationNode"):
        return "segmentation", node, 0
    level = sh_node.GetItemLevel(item_id)
    volumes = _child_volumes(item_id)
    if level == "Study":
        return "study", node, len(volumes)
    if level == "Patient":
        return "patient", node, len(volumes)
    if level == "Folder" or volumes:
        return "folder", node, len(volumes)
    return "other", node, 0


def _child_volumes(item_id):
    import vtk

    sh_node = slicer.mrmlScene.GetSubjectHierarchyNode()
    found = []
    ids = vtk.vtkIdList()
    sh_node.GetItemChildren(item_id, ids, True)
    for index in range(ids.GetNumberOfIds()):
        node = sh_node.GetItemDataNode(ids.GetId(index))
        if node is not None and node.IsA("vtkMRMLScalarVolumeNode"):
            found.append(node)
    return found


class ShoulderSegSubjectHierarchyPlugin:
    def __init__(self, scriptedPlugin):
        self.scriptedPlugin = scriptedPlugin
        scriptedPlugin.name = "ShoulderSeg"
        self.seriesAction = qt.QAction(ACTION_SERIES, scriptedPlugin)
        self.studyAction = qt.QAction(ACTION_STUDY, scriptedPlugin)
        self.protocolAction = qt.QAction(ACTION_PROTOCOL, scriptedPlugin)
        self.seriesAction.connect("triggered()", self.onSeries)
        self.studyAction.connect("triggered()", self.onStudy)
        self.protocolAction.connect("triggered()", self.onProtocol)
        plugin_handler = slicer.qSlicerSubjectHierarchyPluginHandler.instance()
        plugin_handler.registerPlugin(scriptedPlugin)

    def canAddNodeToSubjectHierarchy(self, node, parentItemID):
        return 0.0

    def canOwnSubjectHierarchyItem(self, itemID):
        return 0.0

    def roleForPlugin(self):
        return "N/A"

    def helpText(self):
        return ""

    def icon(self, itemID):
        return qt.QIcon()

    def visibilityIcon(self, visible):
        return slicer.qSlicerSubjectHierarchyPluginHandler.instance().pluginByName("Default").visibilityIcon(visible)

    def editProperties(self, itemID):
        slicer.qSlicerSubjectHierarchyPluginHandler.instance().pluginByName("Default").editProperties(itemID)

    def itemContextMenuActions(self):
        return [self.seriesAction, self.studyAction, self.protocolAction]

    def sceneContextMenuActions(self):
        return []

    def showContextMenuActionsForItem(self, itemID):
        self.seriesAction.visible = False
        self.studyAction.visible = False
        self.protocolAction.visible = False
        if not itemID:
            return
        kind, _node, count = _item_kind(item_id)
        for action in actions_for_item(kind, count):
            if action == ACTION_SERIES:
                self.seriesAction.visible = True
            elif action == ACTION_STUDY:
                self.studyAction.visible = True
            elif action == ACTION_PROTOCOL:
                self.protocolAction.visible = True

    def tooltip(self, itemID):
        return ""

    def setDisplayVisibility(self, itemID, visible):
        slicer.qSlicerSubjectHierarchyPluginHandler.instance().pluginByName("Default").setDisplayVisibility(itemID, visible)

    def getDisplayVisibility(self, itemID):
        return slicer.qSlicerSubjectHierarchyPluginHandler.instance().pluginByName("Default").getDisplayVisibility(itemID)

    def _current(self):
        handler = slicer.qSlicerSubjectHierarchyPluginHandler.instance()
        item_id = handler.currentItem()
        if not item_id:
            raise RuntimeError("No subject hierarchy item is selected")
        return item_id

    def onSeries(self):
        from shoulderseg.runtime import run_consensus_on_volumes

        item_id = self._current()
        node = slicer.mrmlScene.GetSubjectHierarchyNode().GetItemDataNode(item_id)
        run_consensus_on_volumes([node], cross_series=False)

    def onStudy(self):
        from shoulderseg.runtime import run_consensus_on_volumes

        item_id = self._current()
        volumes = _child_volumes(item_id)
        run_consensus_on_volumes(volumes, cross_series=len(volumes) >= 2)

    def onProtocol(self):
        from shoulderseg.runtime import check_segmentation_node

        item_id = self._current()
        node = slicer.mrmlScene.GetSubjectHierarchyNode().GetItemDataNode(item_id)
        check_segmentation_node(node)


_PLUGIN = None


def register_plugin():
    """Create and register the scripted plugin once."""
    global _PLUGIN
    handler = slicer.qSlicerSubjectHierarchyPluginHandler.instance()
    existing = handler.pluginByName("ShoulderSeg")
    if existing is not None:
        return existing
    scripted = slicer.qSlicerSubjectHierarchyScriptedPlugin(None)
    if not scripted.setPythonSource(filePath):
        raise RuntimeError(f"Subject Hierarchy plugin source failed to load: {filePath}")
    _PLUGIN = ShoulderSegSubjectHierarchyPlugin(scripted)
    return scripted
