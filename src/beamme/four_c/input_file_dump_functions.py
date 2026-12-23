# The MIT License (MIT)
#
# Copyright (c) 2018-2026 BeamMe Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""This file defines functions to dump mesh items for 4C."""

from collections import defaultdict as _defaultdict
from collections.abc import Callable as _Callable
from collections.abc import KeysView as _KeysView
from dataclasses import dataclass as _dataclass
from typing import Any as _Any

import numpy as _np
import pyvista as _pv
from fourcipp.fourc_input import FourCInput as _FourCInput

from beamme.core.boundary_condition import BoundaryCondition as _BoundaryCondition
from beamme.core.conf import Geometry as _Geometry
from beamme.core.conf import bme as _bme
from beamme.core.coupling import Coupling as _Coupling
from beamme.core.function import Function as _Function
from beamme.core.geometry_set import GeometrySetBase as _GeometrySetBase
from beamme.core.material import Material as _Material
from beamme.core.mesh import Mesh as _Mesh
from beamme.core.mesh_representation import GeometrySetInfo as _GeometrySetInfo
from beamme.core.mesh_representation import MeshRepresentation as _MeshRepresentation
from beamme.core.mesh_representation import (
    merge_mesh_representations as _merge_mesh_representations,
)
from beamme.core.nurbs_patch import NURBSPatch as _NURBSPatch
from beamme.core.rotation import Rotation as _Rotation
from beamme.four_c.boundary_condition_data import (
    FourCBoundaryConditionData as _FourCBoundaryConditionData,
)
from beamme.four_c.element_data import FourCElementData as _FourCElementData
from beamme.four_c.four_c_types import (
    BeamKirchhoffParametrizationType as _BeamKirchhoffParametrizationType,
)
from beamme.four_c.four_c_types import BeamType as _BeamType
from beamme.four_c.input_file_geometry_set import (
    GeometrySetInputFile as _GeometrySetInputFile,
)
from beamme.four_c.input_file_mappings import (
    INPUT_FILE_MAPPINGS as _INPUT_FILE_MAPPINGS,
)
from beamme.four_c.input_file_utils import (
    contains_yaml_based_geometry as _contains_yaml_based_geometry,
)
from beamme.four_c.input_file_utils import (
    four_cipp_unregister_type as _four_cipp_unregister_type,
)
from beamme.four_c.input_file_utils import (
    get_start_index_functions as _get_start_index_functions,
)
from beamme.four_c.material import (
    get_material_to_i_global_mapping as _get_material_to_i_global_mapping,
)
from beamme.utils.data_structures import (
    compare_nested_dicts_or_lists as _compare_nested_dicts_or_lists,
)
from beamme.utils.data_structures import (
    create_inverse_mapping as _create_inverse_mapping,
)


def get_geometry_set_infos_with_nodal_flag_vector(
    mesh_representation: _MeshRepresentation,
) -> list[_GeometrySetInfo]:
    """Get list of geometry set infos with nodal flag vectors.

    Args:
        mesh_representation: The mesh representation from which we want to get the
            geometry set infos.

    Returns:
        A list of geometry set infos. If the geometry set is a node-set we return it as
        is, if it is a cell-set we compute the nodes connected to the cells and add
        also return this vector.
    """
    geometry_set_infos = mesh_representation.get_geometry_set_infos()
    for info in geometry_set_infos:
        if info.point_flag_vector is None:
            unique_values = _np.unique(
                _np.concatenate(
                    list(
                        mesh_representation.connectivity_iterator(
                            element_indices=_np.flatnonzero(info.cell_flag_vector)
                        )
                    )
                )
            )
            point_flag_vector = _np.zeros(mesh_representation.n_points, dtype=int)
            point_flag_vector[unique_values] = 1
            info.point_flag_vector = point_flag_vector

    return geometry_set_infos


def dump_function(function: _Function, i_global: int) -> dict[str, _Any]:
    """Return the representation of a function in the 4C input file."""
    return {f"FUNCT{i_global + 1}": function.data}


def dump_coupling(coupling):
    """Return the input file representation of the coupling condition."""
    if isinstance(coupling.data, dict):
        data = coupling.data
    else:
        # In this case we have to check which beams are connected to the node.
        # TODO: Coupling also makes sense for different beam types, this can
        # be implemented at some point.
        nodes = coupling.geometry_set.get_points()
        connected_elements = [
            element for node in nodes for element in node.element_link
        ]
        element_types = {type(element) for element in connected_elements}
        if len(element_types) > 1:
            raise TypeError(
                f"Expected a single connected type of beam elements, got {element_types}"
            )
        element_type = element_types.pop()
        if element_type.beam_type is _BeamType.kirchhoff:
            unique_parametrization_flags = {
                type(element).kirchhoff_parametrization
                for element in connected_elements
            }
            if (
                len(unique_parametrization_flags) > 1
                or not unique_parametrization_flags.pop()
                == _BeamKirchhoffParametrizationType.rot
            ):
                raise TypeError(
                    "Couplings for Kirchhoff beams and tangent "
                    "based parametrization not yet implemented."
                )

        data = element_type.get_coupling_dict(coupling.data)

    return data


def dump_nurbs_patch_knotvectors(input_file, nurbs_patch: _NURBSPatch) -> None:
    """Set the knot vectors of the NURBS patch in the input file."""
    patch_data: dict[str, _Any] = {
        "KNOT_VECTORS": [],
    }

    for dir_manifold in range(nurbs_patch.get_nurbs_dimension()):
        knotvector = nurbs_patch.knot_vectors[dir_manifold]
        num_knots = len(knotvector)

        # Check the type of knot vector, in case that the multiplicity of the first and last
        # knot vectors is not p + 1, then it is a closed (periodic) knot vector, otherwise it
        # is an open (interpolated) knot vector.
        knotvector_type = "Interpolated"

        for i in range(nurbs_patch.polynomial_orders[dir_manifold] - 1):
            if (abs(knotvector[i] - knotvector[i + 1]) > _bme.eps_knot_vector) or (
                abs(knotvector[num_knots - 2 - i] - knotvector[num_knots - 1 - i])
                > _bme.eps_knot_vector
            ):
                knotvector_type = "Periodic"
                break

        patch_data["KNOT_VECTORS"].append(
            {
                "DEGREE": nurbs_patch.polynomial_orders[dir_manifold],
                "TYPE": knotvector_type,
                "KNOTS": [
                    knot_vector_val
                    for knot_vector_val in nurbs_patch.knot_vectors[dir_manifold]
                ],
            }
        )

    if "STRUCTURE KNOTVECTORS" in input_file:
        # Get all existing patches in the input file - they will be added to the
        # input file again at the end of this function. By doing it this way, the
        # FourCIPP type converter will be applied to the current patch.
        # This also means that we apply the type converter again already existing
        # patches. But, with the usual number of patches and data size, this
        # should not lead to a measurable performance impact.
        patches = input_file.pop("STRUCTURE KNOTVECTORS")["PATCHES"]
    else:
        patches = []

    patch_data["ID"] = nurbs_patch
    patches.append(patch_data)
    input_file.add({"STRUCTURE KNOTVECTORS": {"PATCHES": patches}})


def get_boundary_condition_section(bc_key, geometry_type) -> str:
    """Get the section name for a boundary condition based on its key and geometry type.

    Args:
        bc_key: The key of the boundary condition.
        geometry_type: The geometry type of the boundary condition.

    Returns:
        The section name for the boundary condition.
    """
    if isinstance(bc_key, str):
        return bc_key
    else:
        return _INPUT_FILE_MAPPINGS["bc_type_and_geometry_type_to_bc_section"][
            (bc_key, geometry_type)
        ]


def dump_mesh_to_input_file(input_file, mesh: _Mesh) -> None:
    """Add a mesh to the input file.

    Internally, we store the geometry information from the mesh in the mesh
    representation of the input file. All other information, e.g., element
    types, materials, boundary conditions and functions will be dumped to the
    4C input file via FourCIPP.

    Args:
        input_file: The input file where we want to add the mesh information.
        mesh: The mesh to be added to the input file.
    """
    # Compute starting index for element types
    start_index_element_types = len(input_file.element_type_id_to_data)

    # Compute starting index for NURBS patches
    nurbs_patches = input_file.sections.get("STRUCTURE KNOTVECTORS", {}).get(
        "PATCHES", []
    )
    start_index_nurbs_patches = len(nurbs_patches)

    # Compute starting index for geometry sets
    start_index_geometry_set = max(
        (
            entry["d_id"]  # We don't need a + 1 here, as this index is index-1 based.
            for section_name in _INPUT_FILE_MAPPINGS[
                "geometry_sets_geometry_to_condition_name"
            ].values()
            for entry in input_file.sections.get(section_name, [])
        ),
        default=0,
    )
    for info in input_file.mesh_representation.get_geometry_set_infos():
        start_index_geometry_set = max(start_index_geometry_set, info.i_global + 1)

    # Compute starting index for functions
    start_index_functions = _get_start_index_functions(input_file.fourc_input)

    # Compute starting index for materials
    start_index_materials = max(
        (material["MAT"] for material in input_file.sections.get("MATERIALS", [])),
        default=0,
    )

    # Get material to global index mapping for the materials in the mesh.
    material_to_i_global = _get_material_to_i_global_mapping(mesh.materials)

    # Get the mesh representation for the mesh.
    (
        mesh_representation,
        mesh_element_type_id_to_data,
        geometry_sets_to_i_global,
        nurbs_patch_to_i_global,
    ) = mesh.get_mesh_representation(material_to_i_global)
    mesh_representation.offset_indices(
        element_type_id_offset=start_index_element_types,
        material_offset=start_index_materials,
        geometry_set_offset=start_index_geometry_set,
    )

    # Add the new element types to the mapping in the input file.
    for element_type_id, element_type_data in mesh_element_type_id_to_data.items():
        input_file.element_type_id_to_data[
            element_type_id + start_index_element_types
        ] = element_type_data
    input_file.mesh_representation = _merge_mesh_representations(
        input_file.mesh_representation, mesh_representation
    )

    # Dump functions to the input file.
    function_to_i_global: dict[_Function, int] = {}
    for i_global, function in enumerate(mesh.functions, start=start_index_functions):
        function_to_i_global[function] = i_global
        input_file.add(dump_function(function, i_global))
    if len(mesh.functions) != len(function_to_i_global):
        raise ValueError("Functions are not unique!")

    # Adapt the FourCIPP type converters such that the correct indices will be dumped.
    input_file.fourc_input.type_converter.register_type(
        _GeometrySetBase,
        lambda _, obj: geometry_sets_to_i_global[obj] + start_index_geometry_set,
    )
    input_file.fourc_input.type_converter.register_type(
        _Function,
        _get_function_converter(input_file.fourc_input, function_to_i_global),
    )
    input_file.fourc_input.type_converter.register_type(
        _Material,
        lambda _, obj: material_to_i_global[obj] + 1 + start_index_materials,
    )
    input_file.fourc_input.type_converter.register_type(
        _NURBSPatch,
        lambda _, obj: nurbs_patch_to_i_global[obj] + 1 + start_index_nurbs_patches,
    )

    def _dump(section_name: str, items: list | _KeysView) -> None:
        """Dump list of items to a section in the input file.

        This function ensures that the dumped items will be appended to the
        existing section in the input file, and that the full data is parsed
        through the FourCIPP type converter again.

        Args:
            section_name: Name of the section
            items: List of items to be dumped
        """
        if not items:
            return
        dumped: list[_Any] = []
        for item in items:
            dump_item = None
            if hasattr(item, "dump_to_list"):
                dump_item = item.dump_to_list()
            elif isinstance(item, _BoundaryCondition):
                dump_item = {"E": item.geometry_set, **item.data}
            elif isinstance(item, _Coupling):
                dump_item = dump_coupling(item)
            else:
                raise TypeError(f"Could not dump {item}")
            dumped.append(dump_item)

        # Go through FourCIPP to convert to native types
        full_item_list = input_file.pop(section_name, [])
        full_item_list.extend(dumped)
        input_file.add({section_name: full_item_list})

    # Dump materials
    _dump("MATERIALS", material_to_i_global.keys())

    # Dump couplings
    # If there are couplings in the mesh, set the link between the nodes
    # and elements, so the couplings can decide which DOFs they couple,
    # depending on the type of the connected beam element.
    if any(
        mesh.boundary_conditions.get((key, _bme.geo.point), [])
        for key in (_bme.bc.point_coupling, _bme.bc.point_coupling_penalty)
    ):
        is_linked_nodes = True
        mesh.set_node_links()
    else:
        is_linked_nodes = False

    # Dump boundary conditions
    for (bc_key, geometry_key), bc_list in mesh.boundary_conditions.items():
        if bc_list:
            section = get_boundary_condition_section(bc_key, geometry_key)
            for boundary_condition in bc_list:
                if isinstance(boundary_condition, _BoundaryCondition):
                    bc_data = boundary_condition.data
                elif isinstance(boundary_condition, _Coupling):
                    bc_data = dump_coupling(boundary_condition)
                else:
                    raise TypeError(
                        f"Got unexpected type {type(boundary_condition)} for boundary condition"
                    )
                input_file.boundary_conditions[section].append(
                    _FourCBoundaryConditionData(
                        geometry_set_id=input_file.fourc_input.type_converter(
                            boundary_condition.geometry_set
                        ),
                        data=input_file.fourc_input.type_converter(bc_data),
                    )
                )

    # If we have previously set the node links, we unlink them here.
    if is_linked_nodes:
        mesh.unlink_nodes()

    # Dump NURBS patch information.
    for element in mesh.elements:
        if isinstance(element, _NURBSPatch):
            dump_nurbs_patch_knotvectors(input_file, element)

    # Reset the custom FourCIPP type converters.
    _four_cipp_unregister_type(input_file.fourc_input, _GeometrySetBase)
    _four_cipp_unregister_type(input_file.fourc_input, _Function)
    _four_cipp_unregister_type(input_file.fourc_input, _Material)
    _four_cipp_unregister_type(input_file.fourc_input, _NURBSPatch)


def dump_boundary_condition_to_input_file(
    input_file, boundary_condition: _BoundaryCondition
) -> None:
    """Dump a boundary condition referencing a GeometrySetInputFile to the 4C input
    file.

    Args:
        input_file: The 4C input file via FourCIPP where the boundary condition will
            be dumped to.
        boundary_condition: The boundary condition to be dumped to the input file.
    """
    if not isinstance(boundary_condition.geometry_set, _GeometrySetInputFile):
        raise TypeError(
            f"Expected a GeometrySetInputFile for the geometry set. Got "
            f"{type(boundary_condition.geometry_set)}"
        )

    section = get_boundary_condition_section(
        boundary_condition.bc_type, boundary_condition.geometry_set.geometry_type
    )

    # Map to track functions that are already dumped to the input file.
    function_to_i_global: dict[_Function, int] = {}
    input_file.fourc_input.type_converter.register_type(
        _Function,
        _get_function_converter(
            input_file.fourc_input,
            function_to_i_global,
            search_existing_functions=True,
        ),
    )
    input_file.boundary_conditions[section].append(
        _FourCBoundaryConditionData(
            geometry_set_id=boundary_condition.geometry_set.get_geometry_set_id(
                input_file.mesh_representation
            ),
            data=input_file.fourc_input.type_converter(boundary_condition.data),
        )
    )
    _four_cipp_unregister_type(input_file.fourc_input, _Function)


def _get_function_converter(
    fourcipp_input_file: _FourCInput,
    function_to_i_global: dict[_Function, int],
    search_existing_functions: bool = False,
) -> _Callable[[_FourCInput, _Function], int]:
    """Get a function that converts Functions in meshes and input files to their
    corresponding index and dumps them if needed.

    Args:
        fourcipp_input_file: The FourCIPP input file where the functions are dumped to.
        function_to_i_global: A mapping from functions to their corresponding index in
            the input file. Functions that are dumped in this function will be added to
            this mapping.
        search_existing_functions: If True, it will be checked before dumping whether a
            function with the same data is already present in the input file.
    Returns:
        A function that takes a FourCIPP input file and a function and returns the
        corresponding index in the input file. If the function is not yet dumped to the
        input file, it will be dumped.
    """

    @_dataclass
    class NextFunctionId:
        """Class to hold the next id for the functions to be dumped to the input file.

        By making this a dataclass, we can modify the next_id attribute in the nested
        function without having to declare it as nonlocal.
        """

        next_id: int = 0

    function_state = NextFunctionId(
        next_id=_get_start_index_functions(fourcipp_input_file)
    )

    def _function_converter(_, function: _Function) -> int:
        """Convert a function to its corresponding index in the input file.

        Args:
            _: The converter object (not used in this function).
            function: The function to be converted. It is first checked if this
                function is already dumped to the input file. If not, it is checked
                if a function is in the input file that has the same data as the given
                function. If no such function is found, the given function is dumped to
                the input file.

        Returns:
            The index of the function in the input file.
        """
        if function in function_to_i_global:
            return function_to_i_global[function] + 1

        if search_existing_functions:
            for function_section in [
                section
                for section in fourcipp_input_file.sections
                if section.startswith("FUNCT")
            ]:
                if _compare_nested_dicts_or_lists(
                    fourcipp_input_file.sections[function_section],
                    function.data,
                    atol=_bme.eps_input_file,
                    rtol=_bme.eps_input_file,
                ):
                    function_id = int(function_section.split("FUNCT")[-1]) - 1
                    function_to_i_global[function] = function_id
                    return function_id + 1

        # No equivalent function was found in the input file, so we dump the function
        # to the input file.
        function_id = function_state.next_id
        fourcipp_input_file.combine_sections(dump_function(function, function_id))
        function_to_i_global[function] = function_id
        function_state.next_id += 1

        return function_id + 1

    return _function_converter


def dump_mesh_representation_to_input_file_yaml(
    fourc_input: _FourCInput,
    mesh_representation: _MeshRepresentation,
    element_type_id_to_data: dict[int, _FourCElementData],
    boundary_conditions: dict[str, list[_FourCBoundaryConditionData]],
) -> None:
    """Dump the information contained in the mesh representation to the 4C input file
    via FourCIPP, in yaml format.

    Args:
        fourc_input: 4C input file via FourCIPP where the mesh information data will be dumped to.
        mesh_representation: The mesh representation that is added to the input file.
        element_type_id_to_data: The mapping between element type ID and the element type data.
        boundary_conditions: The boundary conditions in the input file.
    """
    # Compute the starting indices for the nodes and elements entities.
    start_index_nodes = len(fourc_input.sections.get("NODE COORDS", []))
    start_index_elements = sum(
        len(fourc_input.sections.get(section, []))
        for section in ("FLUID ELEMENTS", "STRUCTURE ELEMENTS")
    )

    def _dump(section_name: str, dictionary_list: list):
        """Append the given list of dictionaries to the section in the input file."""
        if len(dictionary_list) == 0:
            return
        full_item_list = fourc_input.pop(section_name, [])
        full_item_list.extend(dictionary_list)
        fourc_input.combine_sections({section_name: full_item_list})

    # Dump node information to the input file.
    node_data_list = []
    for i_node, (point, point_type, cp_weight) in enumerate(
        zip(
            mesh_representation.points,
            mesh_representation.data_iterator("point_data", "point_type"),
            mesh_representation.data_iterator("point_data", "control_point_weight"),
        ),
        start=start_index_nodes,
    ):
        node_type = _bme.node_type(point_type)
        node_id = i_node + 1
        if node_type == _bme.node_type.node or node_type == _bme.node_type.cosserat:
            node_data_list.append(
                {
                    "id": node_id,
                    "COORD": point,
                    "data": {"type": "NODE"},
                }
            )
        elif node_type == _bme.node_type.control_point:
            node_data_list.append(
                {
                    "id": node_id,
                    "COORD": point,
                    "data": {
                        "type": "CP",
                        "weight": cp_weight,
                    },
                }
            )
        else:
            raise ValueError(f"Unknown node type {node_type} for node {i_node + 1}")
    _dump("NODE COORDS", node_data_list)

    # Dump element information to the input file.
    element_list = []
    for i_element, (
        connectivity,
        element_type_id,
        element_material_id,
    ) in enumerate(
        zip(
            mesh_representation.connectivity_iterator(),
            mesh_representation.data_iterator("cell_data", "element_type_id"),
            mesh_representation.data_iterator("cell_data", "material_id"),
        )
    ):
        element_type_data = element_type_id_to_data[int(element_type_id)]

        node_ordering = _INPUT_FILE_MAPPINGS[
            "four_c_cell_to_connectivity_mapping_from_vtk"
        ].get(element_type_data.four_c_cell, None)
        if node_ordering is not None:
            connectivity = connectivity[node_ordering]

        additional_element_data = None
        if _INPUT_FILE_MAPPINGS["four_c_type_to_requires_triads"].get(
            element_type_data.four_c_type, False
        ):
            # The numpy quaternion package can return rotation vectors outside
            # the range of -pi to pi, which can cause issues in testing comparisons.
            # To avoid this, we convert the rotations to BeamMe internal rotations
            # and extract the rotation vectors again, ensuring they are in the
            # correct range.
            # This is super slow, but for now keep it, as a mesh based output is to
            # be preferred when performance is of importance.
            if "rotation_vector" not in mesh_representation.point_data:
                raise KeyError(
                    f"Rotation vectors are required for type {element_type_data.four_c_type}, but "
                    "no rotation vectors found in the mesh representation!"
                )
            rotations = [
                _Rotation.from_rotation_vector(rotation_vector)
                for rotation_vector in mesh_representation.point_data[
                    "rotation_vector"
                ][connectivity]
            ]
            additional_element_data = {
                "TRIADS": _np.array(
                    [rotation.get_rotation_vector() for rotation in rotations]
                ).ravel()
            }

        element_list.append(
            element_type_data.get_yaml_dict(
                element_id=start_index_elements + i_element,
                connectivity=start_index_nodes + connectivity,
                element_material_id=element_material_id,
                additional_element_data=additional_element_data,
            )
        )
    _dump("STRUCTURE ELEMENTS", element_list)

    # Dump geometry sets to the input file.
    # We first create a mapping from the geometry type to a dictionary which maps the
    # global geometry set ID to the name of the info object. This is required for the
    # sorting later on.
    geometry_set_infos = get_geometry_set_infos_with_nodal_flag_vector(
        mesh_representation
    )
    geometry_type_to_geometry_infos: dict[_Geometry, dict[int, _GeometrySetInfo]] = (
        _defaultdict(dict)
    )
    for geometry_set_info in geometry_set_infos:
        geometry_type_to_geometry_infos[geometry_set_info.geometry_type][
            geometry_set_info.i_global
        ] = geometry_set_info
    for geometry_type, id_to_info in geometry_type_to_geometry_infos.items():
        geometry_set_list = []
        # We sort the keys here to ensure that the geometry sets are dumped in the
        # correct order.
        sorted_ids = sorted(id_to_info.keys())
        for i_global in sorted_ids:
            info = id_to_info[i_global]
            node_indices = _np.nonzero(info.point_flag_vector)[0]
            geometry_set_list.extend(
                [
                    {
                        "type": "NODE",
                        "node_id": start_index_nodes + node_index + 1,
                        "d_type": _INPUT_FILE_MAPPINGS[
                            "geometry_sets_geometry_to_entry_name"
                        ][geometry_type],
                        "d_id": i_global + 1,
                    }
                    for node_index in node_indices
                ]
            )
        _dump(
            _INPUT_FILE_MAPPINGS["geometry_sets_geometry_to_condition_name"][
                geometry_type
            ],
            geometry_set_list,
        )

    # Add the boundary conditions to the input file.
    for section, input_file_bc in boundary_conditions.items():
        bc_list = fourc_input.pop(section, [])
        for boundary_condition in input_file_bc:
            bc_list.append(boundary_condition.dump_to_input_file_yaml())
        fourc_input.combine_sections({section: bc_list})


def dump_mesh_representation_to_input_file_vtu(
    fourc_input: _FourCInput,
    mesh_representation: _MeshRepresentation,
    element_type_id_to_data: dict[int, _FourCElementData],
    boundary_conditions: dict[str, list[_FourCBoundaryConditionData]],
) -> _pv.UnstructuredGrid:
    """Dump the input file to a vtu mesh data format.

    This function does two things:
        - Create the vtu file containing the mesh information from the mesh
          representation.
        - Dump the information required for a vtu mesh format to the FourCIPP
          input file.

    Args:
        fourc_input: FourCIPP input file where the mesh information data will be
            dumped to.
        mesh_representation: The mesh representation that is added to the input file.
        element_type_id_to_data: The mapping between element type ID and the element
            type data.
        boundary_conditions: The boundary conditions in the input file.

    Returns:
        The unstructured grid containing the vtu mesh.
    """
    # VTU output can not be combined with yaml output.
    if _contains_yaml_based_geometry(fourc_input):
        raise ValueError(
            "Mesh output in `vtu` format is not possible if there are yaml nodes or "
            "elements in the input file."
        )

    # VTU output can not be combined with existing STRUCTURE GEOMETRY section.
    if "STRUCTURE GEOMETRY" in fourc_input:
        raise ValueError(
            "Mesh output in `vtu` format is not possible if there is already a "
            "STRUCTURE GEOMETRY section in the input file."
        )

    # Get a pyvista grid representing the mesh representation
    grid = mesh_representation.get_pyvista_grid()

    # Check which element types need triads.
    element_type_ids_with_triads: set[int] = set()
    triad_n_nodes: set[int] = set()
    requires_triads = _INPUT_FILE_MAPPINGS["four_c_type_to_requires_triads"]
    cell_to_type_and_n_nodes = _INPUT_FILE_MAPPINGS[
        "four_c_cell_to_element_type_and_n_nodes"
    ]
    for (
        i_element_type,
        element_data,
    ) in element_type_id_to_data.items():
        if requires_triads.get(element_data.four_c_type, False):
            n_nodes = cell_to_type_and_n_nodes[element_data.four_c_cell][1]
            element_type_ids_with_triads.add(i_element_type)
            triad_n_nodes.add(n_nodes)

    # Get the indices of the elements where we need triad information.
    triad_info_indices = _np.flatnonzero(
        _np.isin(
            mesh_representation.cell_data["element_type_id"],
            list(element_type_ids_with_triads),
        )
    )

    # Extract the triad information for each element where we need it.
    if len(triad_info_indices) > 0:
        rotation_vectors = mesh_representation.point_data["rotation_vector"]
        element_rotation_vectors = {
            n_nodes: _np.zeros((mesh_representation.n_cells, 3 * n_nodes))
            for n_nodes in triad_n_nodes
        }
        beam_connectivity_mapping = _INPUT_FILE_MAPPINGS["beam_vtk_mapping_to_four_c"]
        for i_element, connectivity in zip(
            triad_info_indices,
            mesh_representation.connectivity_iterator(
                element_indices=triad_info_indices
            ),
        ):
            # The order of the element rotation vectors has to be consistent with the
            # connectivity in 4C, not the one we write to vtu. Thus, we have to reorder
            # the connectivity here.
            n_nodes = len(connectivity)
            element_rotation_vectors[n_nodes][i_element] = rotation_vectors[
                connectivity[beam_connectivity_mapping[n_nodes]]
            ].ravel()
        for n_nodes, element_rotation_vector in element_rotation_vectors.items():
            grid.cell_data[f"element_rotation_vector_{n_nodes}"] = (
                element_rotation_vector
            )

    # Get the block IDs for each cell (elements with the same material and element data are in the same block).
    element_type_and_material_to_block_id: dict[tuple[int, int], int] = {}
    cell_block_id = _np.empty(mesh_representation.n_cells, dtype=int)
    for i_cell, (element_type_id, material_id) in enumerate(
        zip(
            mesh_representation.data_iterator("cell_data", "element_type_id"),
            mesh_representation.data_iterator("cell_data", "material_id"),
        )
    ):
        key = (int(element_type_id), int(material_id))
        if key not in element_type_and_material_to_block_id:
            element_type_and_material_to_block_id[key] = len(
                element_type_and_material_to_block_id
            )
        cell_block_id[i_cell] = element_type_and_material_to_block_id[key]
    grid.cell_data["block_id"] = cell_block_id

    # Add the element blocks to the input file.
    cell_block_id_to_element_type_and_material = _create_inverse_mapping(
        element_type_and_material_to_block_id
    )
    element_blocks = []
    for i_block in sorted(cell_block_id_to_element_type_and_material.keys()):
        element_type_id, material_id = cell_block_id_to_element_type_and_material[
            i_block
        ]
        element_data = element_type_id_to_data[element_type_id]
        additional_data = None
        has_triads = requires_triads.get(element_data.four_c_type, False)
        if has_triads:
            n_nodes = cell_to_type_and_n_nodes[element_data.four_c_cell][1]
            additional_data = {
                "NODAL_ROTATION_VECTORS": (f"element_rotation_vector_{n_nodes}")
            }
        element_blocks.append(
            element_data.get_block_dict(i_block, material_id, additional_data)
        )
    fourc_input.combine_sections(
        {
            "STRUCTURE GEOMETRY": {
                "FILE": "TO_BE_DEFINED",
                "SHOW_INFO": "detailed_summary",
                "ELEMENT_BLOCKS": element_blocks,
            }
        }
    )

    # Add geometry sets from the mesh representation to the VTU grid.
    geometry_set_infos = get_geometry_set_infos_with_nodal_flag_vector(
        mesh_representation
    )
    geometry_sets_in_mr: dict[int, _GeometrySetInfo] = {}
    for geometry_set_info in geometry_set_infos:
        geometry_set_id = geometry_set_info.i_global
        geometry_sets_in_mr[geometry_set_id] = geometry_set_info
        if geometry_set_info.name is not None:
            data_array_name = geometry_set_info.name
        else:
            data_array_name = f"point_set_{geometry_set_id}"
        if data_array_name in grid.point_data:
            raise ValueError(
                f"Data array name {data_array_name} for geometry set {geometry_set_id} "
                "already exists in the VTU grid. Please ensure that the geometry set names "
                "in the mesh representation do not conflict with existing data array names."
            )
        grid.point_data[data_array_name] = geometry_set_info.point_flag_vector

    # Add definition of the boundary conditions (geometry sets defined in the vtu
    # mesh) to the yaml input file.
    for section, input_file_bc in boundary_conditions.items():
        bc_list = fourc_input.pop(section, [])
        for boundary_condition in input_file_bc:
            bc_list.append(
                boundary_condition.dump_to_input_file_vtu(geometry_sets_in_mr)
            )
        fourc_input.combine_sections({section: bc_list})

    # Return the vtu grid.
    return grid
