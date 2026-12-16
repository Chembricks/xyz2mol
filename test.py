
import numpy as np
import pytest
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdmolops

import xyz2mol as x2m

__TEST_SMILES__ = [
    'C[C-](c1ccccc1)C',
    'C[C-](C)c1ccccc1',
    'C=C([O-])CC',
    'C=C([NH3+])CC',
    'CC(=O)[O-]',
    'C[N+](=O)[O-]',
    'CS(CC)(=O)=O',
    'CS([O-])(=O)=O',
    'C=C(C)CC',
    'CC(C)CC',
    'C=C(N)CC',
    'C=C(C)C=C',
    'C#CC=C',
    'c1ccccc1',
    'c1ccccc1c1ccccc1',
    '[NH3+]CS([O-])(=O)=O',
    'CC(NC)=O',
    '[O-]c1ccccc1',
    'O=C(C=C1)C=CC1=CCC([O-])=O',
    'C#CC#C',
    'Cc1ccc(cc1)C1C=CC2C(C=CC2(C#N)C#N)=CC=1',
    # 'C[NH+]=C([O-])CC[NH+]=C([O-])C',
    # 'C[NH+]=CC=C([O-])C',
    '[C+](C)(C)CC[C-](C)(C)',
    'O=C(C=C1)C=CC1=CCC([O-])=O',
    # 'O=C([CH-]C=CC(C([O-])=O)=O)[O-]',
    '[O-]c1ccccc1',
    # 'CNC(C(C)=[NH+][CH-]CC(O)=O)=O',
    # "[CH2][CH2][CH]=[CH][CH2]",
    'Cc1ccc(cc1)C1C=CC2C(C=CC2(C#N)C#N)=CC=1',
    'CC1C=CC2C(C=CC2(C)C)=CC=1',
    'CC1=CC=C(C=CC2)C2C=C1',
    'CC1=CC=C(C2=CC=CC=C2)C=C1',
    'C1(CC2=CC=CC=C2)=CC=CC=C1',
    '[O-]c1ccccc1[O-]',
    'C[N+](=O)[O-]',
    'N#CC(C#N)=CC=C1C=CC=CC(=C1)c1ccc(cc1)[N+](=O)[O-]',
    'CNC([O-])=C([NH+]=C/CC(O)=O)C',
    # 'Cc1cn(C2CC(O)C(COP(=O)([O-])OP(=O)([O-])OC3OC(C)C([NH3+])C(O)C3O)O2)c(=O)[nH]c1=O', # works, just slow
]

__TEST_FILES__ = [
    ("examples/ethane.xyz", 0, "CC"),
    ("examples/acetate.xyz", -1, "CC(=O)[O-]"),
    ("examples/chiral_stereo_test.xyz", 0, "C/C=C/[C@@H](C)F"),
    ("examples/propylbenzene.xyz", -1, "C[C-](C)c1ccccc1"),
]

def get_atoms(mol):
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    return atoms

def get_mol(smiles):
    mol = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    charge = Chem.GetFormalCharge(mol)
    mol = Chem.AddHs(mol)
    return mol

def generate_structure_from_smiles(smiles):

    # Generate a 3D structure from smiles

    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)

    status = AllChem.EmbedMolecule(mol)
    status = AllChem.UFFOptimizeMolecule(mol)

    conformer = mol.GetConformer()
    coordinates = conformer.GetPositions()
    coordinates = np.array(coordinates)

    atoms = get_atoms(mol)

    return atoms, coordinates

@pytest.mark.parametrize("smiles", __TEST_SMILES__)
def test_smiles_from_adjacent_matrix(smiles):

    charged_fragments = True
    quick = True

    # Cut apart the smiles
    mol = get_mol(smiles)
    atoms = get_atoms(mol)
    charge = Chem.GetFormalCharge(mol)
    adjacent_matrix = Chem.GetAdjacencyMatrix(mol)

    #
    mol = Chem.RemoveHs(mol)
    canonical_smiles = Chem.MolToSmiles(mol)

    # Define new molecule template from atoms
    new_mol = x2m.get_proto_mol(atoms)

        # reconstruct the molecule from adjacent matrix, atoms and total charge
    new_mols = x2m.AC2mol(new_mol, adjacent_matrix, atoms, charge, charged_fragments, quick)
    
    new_mol_smiles_list = []
    for new_mol in new_mols:
        new_mol = Chem.RemoveHs(new_mol)
        new_mol_smiles = Chem.MolToSmiles(new_mol)

        new_mol_smiles_list.append(new_mol_smiles)

    assert canonical_smiles in new_mol_smiles_list

    return

@pytest.mark.parametrize("smiles", __TEST_SMILES__)
def test_smiles_from_coord_vdw(smiles):

    # The answer
    mol = Chem.MolFromSmiles(smiles)
    charge = Chem.GetFormalCharge(mol)
    canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=False)

    # generate forcefield coordinates
    atoms, coordinates = generate_structure_from_smiles(smiles)

    # Generate molobj from atoms, charge and coordinates
    mols = x2m.xyz2mol(atoms, coordinates, charge=charge)

    smiles_list = []
    for mol in mols:
    # For this test, remove chira. clean and canonical
        Chem.Kekulize(mol)
        mol = Chem.RemoveHs(mol)
        Chem.RemoveStereochemistry(mol)
        smiles = Chem.MolToSmiles(mol, isomericSmiles=False)

        # Please look away. A small hack that removes the explicit hydrogens
        mol = Chem.MolFromSmiles(smiles)
        smiles = Chem.MolToSmiles(mol)
        smiles_list.append(smiles)

    assert canonical_smiles in smiles_list

    return


@pytest.mark.parametrize("smiles", __TEST_SMILES__)
def test_smiles_from_coord_huckel(smiles):

    # The answer
    mol = Chem.MolFromSmiles(smiles)
    charge = Chem.GetFormalCharge(mol)
    canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=False)

    # generate forcefield coordinates
    atoms, coordinates = generate_structure_from_smiles(smiles)

    # Generate molobj from atoms, charge and coordinates
    mols = x2m.xyz2mol(atoms, coordinates, charge=charge, use_huckel=True)

    smiles_list = []
    for mol in mols:
        # For this test, remove chira. clean and canonical
        Chem.Kekulize(mol)
        mol = Chem.RemoveHs(mol)
        Chem.RemoveStereochemistry(mol)
        smiles = Chem.MolToSmiles(mol, isomericSmiles=False)

        # Please look away. A small hack that removes the explicit hydrogens
        mol = Chem.MolFromSmiles(smiles)
        smiles = Chem.MolToSmiles(mol)
        smiles_list.append(smiles)

    assert canonical_smiles in smiles_list

    return


@pytest.mark.parametrize("filename, charge, answer", __TEST_FILES__)
def test_smiles_from_xyz_files(filename, charge, answer):

    charged_fragments = True
    quick = True

    atoms, charge_read, coordinates = x2m.read_xyz_file(filename)

    mols = x2m.xyz2mol(atoms, coordinates, charge=charge)

    smiles_list = []
    for mol in mols:
        mol = Chem.RemoveHs(mol)

        smiles = Chem.MolToSmiles(mol)
        smiles_list.append(smiles)

    assert answer in smiles_list

    return


# Contacts across a small ring are not bonds: get_AC and drop_ring_closing_contacts.
#
# Two things have to stay true together, and the tests below are split along them: the false
# contact goes, and the real bonds of real three-membered rings stay.

# Thietane 1,1-dioxide: an MMFF94 geometry, frozen here so that the tests do not depend on what a
# later rdkit embeds. Sulfur (index 1) is 1.770 A from carbons 3 and 5, which are its neighbours,
# and 2.342 A from carbon 4 across the ring; the S-C limit of the distance criterion is 2.353 A.
__THIETANE_DIOXIDE_SMILES__ = "O=S1(=O)CCC1"
__THIETANE_DIOXIDE_ATOMS__ = [8, 16, 8, 6, 6, 6, 1, 1, 1, 1, 1, 1]
__THIETANE_DIOXIDE_COORDINATES__ = [
    [1.8364, 0.1016, -1.5502],
    [1.2304, 0.1346, -0.2367],
    [1.9876, 0.3308, 0.9813],
    [-0.2730, 1.0692, -0.2337],
    [-0.9736, -0.0785, 0.5255],
    [0.0025, -1.1268, -0.0513],
    [-0.6526, 1.2468, -1.2448],
    [-0.2083, 2.0164, 0.3070],
    [-0.9097, 0.0202, 1.6165],
    [-2.0247, -0.2320, 0.2639],
    [-0.3014, -1.5539, -1.0122],
    [0.2864, -1.9284, 0.6347],
]
__SULFUR__ = 1
__CARBON_ACROSS__ = 4

__SMALL_RING_SMILES__ = [
    'C1CC1',  # cyclopropane
    'C1CS1',  # thiirane
    'C1CO1',  # oxirane
    'C1CN1',  # aziridine
    'C1=CC1',  # cyclopropene
    'O=S1(=O)CC1',  # thiirane 1,1-dioxide: the ring the rule must not open
    'C1C2CC12',  # bicyclo[1.1.0]butane: its central bond closes two three-membered rings
    'C1CCC1',  # cyclobutane
    'C1CSC1',  # thietane
    'O=S1CCC1',  # thietane 1-oxide
    'O=S1(=O)CCCC1',  # sulfolane
]

__CARBON_RADII_SUM__ = 2 * Chem.GetPeriodicTable().GetRcovalent(6)


def carbon_neighbours(adjacent_matrix, atom_idx, atoms):
    return sorted(
        other_idx for other_idx, bonded in enumerate(adjacent_matrix[atom_idx])
        if bonded and atoms[other_idx] == 6
    )


def distance_matrix(coordinates):
    coordinates = np.array(coordinates, dtype=float)
    return np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=-1)


def carbon_triangle(side_01, side_12, side_02):
    # Three carbons in a plane with the given distances; all three pairs marked bonded.
    x = (side_01**2 + side_02**2 - side_12**2) / (2 * side_01)
    y = (side_02**2 - x**2) ** 0.5
    coordinates = [[0.0, 0.0, 0.0], [side_01, 0.0, 0.0], [x, y, 0.0]]
    adjacent_matrix = np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)
    return adjacent_matrix, [6, 6, 6], distance_matrix(coordinates)


def bonds(adjacent_matrix):
    return sorted((int(i), int(j)) for i, j in np.argwhere(np.triu(adjacent_matrix) != 0))


def test_frozen_geometry_has_the_contact_the_distance_criterion_takes_for_a_bond():

    # Without this the tests below could pass on a geometry that never needed the rule.
    _, mol = x2m.xyz2AC_vdW(__THIETANE_DIOXIDE_ATOMS__, __THIETANE_DIOXIDE_COORDINATES__)
    raw = x2m.get_AC(mol, ring_closing_factor=None)

    assert carbon_neighbours(raw, __SULFUR__, __THIETANE_DIOXIDE_ATOMS__) == [3, 4, 5]

    return


def test_thietane_dioxide_sulfur_keeps_two_carbons():

    _, mol = x2m.xyz2AC_vdW(__THIETANE_DIOXIDE_ATOMS__, __THIETANE_DIOXIDE_COORDINATES__)
    raw = x2m.get_AC(mol, ring_closing_factor=None)
    cleaned = x2m.get_AC(mol)

    assert carbon_neighbours(cleaned, __SULFUR__, __THIETANE_DIOXIDE_ATOMS__) == [3, 5]

    # Exactly one pair went, and nothing else moved.
    changed = sorted((int(i), int(j)) for i, j in np.argwhere(raw != cleaned))
    assert changed == [(__SULFUR__, __CARBON_ACROSS__), (__CARBON_ACROSS__, __SULFUR__)]

    return


def test_thietane_dioxide_from_coordinates():

    # Before the rule AC2BO stopped the interpreter here: carbon 4 had five neighbours.
    mols = x2m.xyz2mol(__THIETANE_DIOXIDE_ATOMS__, __THIETANE_DIOXIDE_COORDINATES__, charge=0)

    smiles_list = [Chem.MolToSmiles(Chem.RemoveHs(mol)) for mol in mols]
    answer = Chem.MolToSmiles(Chem.MolFromSmiles(__THIETANE_DIOXIDE_SMILES__))

    assert answer in smiles_list

    return


@pytest.mark.parametrize("smiles", __SMALL_RING_SMILES__)
def test_small_rings_keep_their_bonds(smiles):

    # Every side of a real three-membered ring is an ordinary bond and has to survive.
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)

    atoms = get_atoms(mol)
    coordinates = mol.GetConformer().GetPositions()
    adjacent_matrix, _ = x2m.xyz2AC(atoms, coordinates, 0)

    assert np.array_equal(adjacent_matrix, Chem.GetAdjacencyMatrix(mol))

    return


def test_only_a_side_beyond_the_factor_is_dropped():

    adjacent_matrix, atoms, dMat = carbon_triangle(1.52, 1.52, 1.27 * __CARBON_RADII_SUM__)

    assert bonds(x2m.drop_ring_closing_contacts(adjacent_matrix, atoms, dMat)) == [(0, 1), (1, 2)]

    return


def test_a_side_within_the_factor_stays():

    # The factor is cautious on purpose: 1.22 x the radii is a bond in some strained cages.
    assert x2m.__RING_CLOSING_FACTOR__ > 1.22
    adjacent_matrix, atoms, dMat = carbon_triangle(1.52, 1.52, 1.22 * __CARBON_RADII_SUM__)

    assert bonds(x2m.drop_ring_closing_contacts(adjacent_matrix, atoms, dMat)) == [(0, 1), (0, 2), (1, 2)]

    return


@pytest.mark.parametrize("side_12, side_02, answer", [
    (1.27, 1.29, [(0, 1), (1, 2)]),
    (1.29, 1.27, [(0, 1), (0, 2)]),
])
def test_of_two_long_sides_only_the_longer_goes(side_12, side_02, answer):

    # With the longer one gone the other closes no ring, so the ordinary criterion keeps it.
    # Both orders, so that "the first one found" does not pass for "the longer one".
    adjacent_matrix, atoms, dMat = carbon_triangle(
        1.52, side_12 * __CARBON_RADII_SUM__, side_02 * __CARBON_RADII_SUM__
    )

    assert bonds(x2m.drop_ring_closing_contacts(adjacent_matrix, atoms, dMat)) == answer

    return


def test_a_long_pair_that_closes_no_ring_stays():

    # A stretched bond on its own is what the wide margin of the distance criterion is for.
    dMat = distance_matrix([[0.0, 0.0, 0.0], [1.29 * __CARBON_RADII_SUM__, 0.0, 0.0]])
    adjacent_matrix = np.array([[0, 1], [1, 0]])

    assert bonds(x2m.drop_ring_closing_contacts(adjacent_matrix, [6, 6], dMat)) == [(0, 1)]

    return


def test_pairs_with_hydrogen_are_left_alone():

    pt = Chem.GetPeriodicTable()
    carbon_hydrogen = 1.29 * (pt.GetRcovalent(6) + pt.GetRcovalent(1))
    adjacent_matrix, _, dMat = carbon_triangle(1.52, carbon_hydrogen, carbon_hydrogen)

    assert bonds(x2m.drop_ring_closing_contacts(adjacent_matrix, [6, 6, 1], dMat)) == [(0, 1), (0, 2), (1, 2)]

    return


def test_ring_closing_factor_none_switches_the_rule_off():

    adjacent_matrix, atoms, dMat = carbon_triangle(1.52, 1.52, 1.27 * __CARBON_RADII_SUM__)
    untouched = x2m.drop_ring_closing_contacts(adjacent_matrix, atoms, dMat, ring_closing_factor=None)

    assert np.array_equal(untouched, adjacent_matrix)

    return


def test_drop_ring_closing_contacts_does_not_modify_its_input():

    adjacent_matrix, atoms, dMat = carbon_triangle(1.52, 1.52, 1.27 * __CARBON_RADII_SUM__)
    before = np.array(adjacent_matrix)
    cleaned = x2m.drop_ring_closing_contacts(adjacent_matrix, atoms, dMat)

    assert np.array_equal(adjacent_matrix, before)
    assert not np.array_equal(cleaned, before)

    return


if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--test-type', type=str, help="")
    parser.add_argument('-s', '--smiles', help="")
    args = parser.parse_args()

    for smiles in __TEST_SMILES__:
        test_smiles_from_adjacent_matrix(smiles)
        print(True, smiles)

    for filename, charge, answer in __TEST_FILES__:
        test_smiles_from_xyz_files(filename, charge, answer)
        print(True, answer)

    for smiles in __TEST_SMILES__:
        test_smiles_from_coord_vdw(smiles)
        print(True, smiles)

    for smiles in __TEST_SMILES__:
        test_smiles_from_coord_huckel(smiles)
        print(True, smiles)
