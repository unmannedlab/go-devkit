"""Quickstart example demonstrating calibration, ontology, radar decoding, and evaluation."""

from go_devkit import Calibration, Ontology, list_sequences


def main() -> None:
    clean_2025 = list_sequences(campaign="2025", clean_only=True)
    print(f"Clean 2025 sequences ({len(clean_2025)}):")
    for s in clean_2025:
        print(f"  - {s.name}: {s.length_km:.2f} km, {s.duration_min:.1f} min")

    calib = Calibration.for_sequence(clean_2025[0].name)
    T_lwir_lidar = calib.get_transform("lester/lwir_front_link", "lester/ouster_center_link")
    print("\nT_lwir_lidar translation (m):", T_lwir_lidar[:3, 3].round(4).tolist())
    print("T_lidar_radar translation (m):", calib.T_lidar_radar[:3, 3].round(4).tolist())

    ont = Ontology.load()
    print(f"\nOntology '{ont.name}' has {ont.num_classes} classes:", ", ".join(ont.class_names))


if __name__ == "__main__":
    main()
