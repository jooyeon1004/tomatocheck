"""MATA: offline demo by default. No credentials or network needed for the demo."""
import json
from collections import Counter
from uuid import uuid4

CLASS_MAPPING = {
    "ripe": "ripe",
    "unripe": "unripe",
    "half_ripe": "unripe",
    "anthracnose": "infectious_disease",
    "brown_rugose": "infectious_disease",
    "mold": "infectious_disease",
    "rotten": "infectious_disease",
    "blossom_end_rot": "non_infectious_disease",
    "fruit_cracking": "non_infectious_disease",
    "sunscald": "non_infectious_disease",
}


def document_id(value):
    if not isinstance(value, str) or not value.strip() or "/" in value or value in (".", ".."):
        raise ValueError("Expected a non-empty document ID without slashes")
    return value


def open_firestore():
    """Explicit use only. Uses Application Default Credentials outside this repository."""
    import firebase_admin
    from firebase_admin import firestore
    try:
        app = firebase_admin.get_app()
    except ValueError:
        app = firebase_admin.initialize_app()
    return firestore.client(app=app)


def server_time():
    from firebase_admin import firestore
    return firestore.SERVER_TIMESTAMP


def check_connection(db):
    """Read one reference without changing existing farm data."""
    return db.collection("farm_data").document("Zone_A").get().exists


class TomatoProjectConnector:
    """One instance per zone. Collect and upload sequentially in one worker."""
    def __init__(self, zone_name):
        self.zone = document_id(zone_name)
        self.counts = Counter()
        self.unknown = Counter()
        self._pending_id = None

    def collect_data(self, raw_labels):
        if self._pending_id is not None:
            raise RuntimeError("Retry the pending upload before collecting new labels")
        if isinstance(raw_labels, str):
            raise TypeError("Pass a list of labels, not a single string")
        labels = list(raw_labels)
        if any(not isinstance(label, str) for label in labels):
            raise TypeError("Every label must be a string")
        for label in labels:
            category = CLASS_MAPPING.get(label)
            if category is None:
                self.unknown[label] += 1
            else:
                self.counts[category] += 1

    def summary(self):
        total = sum(self.counts.values())
        if total == 0:
            return None
        stats = {key: self.counts[key] for key in dict.fromkeys(CLASS_MAPPING.values())}
        return {
            "zone": self.zone,
            "stats": stats,
            "total_count": total,
            "health_score": round(100 * (stats["ripe"] + stats["unripe"]) / total, 2),
        }

    def aggregate_and_upload(self, db):
        """Explicit write. Preserve counts and the history ID if the batch fails."""
        packet = self.summary()
        if packet is None:
            return None
        packet["last_updated"] = server_time()
        zone_ref = db.collection("farm_data").document(self.zone)
        self._pending_id = self._pending_id or uuid4().hex
        history = zone_ref.collection("history").document(self._pending_id)
        batch = db.batch()
        batch.set(zone_ref, packet, merge=True)
        batch.set(history, packet)
        batch.commit()
        self.counts.clear()
        self._pending_id = None
        return history.id


def command_fields(move, speed=0, power=True):
    if move not in ("STOP", "FORWARD", "BACKWARD", "LEFT", "RIGHT"):
        raise ValueError("Unknown command")
    if type(speed) is not int or not 0 <= speed <= 100 or type(power) is not bool:
        raise ValueError("Supply an integer speed from 0 to 100 and boolean power")
    if not power or move == "STOP" or speed == 0:
        move, speed = "STOP", 0
    return {"power": power, "command": move, "speed": speed}


class RobotController:
    """Write command documents only. Device-side execution is outside this example."""
    def __init__(self, db, robot_id):
        self.doc_ref = db.collection("tank_control").document(document_id(robot_id))

    def initialize_robot(self):
        self.doc_ref.set({**command_fields("STOP", power=False),
                          "updated_at": server_time(), "sender": "system"}, merge=True)

    def send_command(self, move, speed=0, power=True):
        fields = command_fields(move, speed, power)
        self.doc_ref.update({**fields, "updated_at": server_time(), "sender": "Remote"})


def simulate():
    """Replay the five one-second samples immediately without an external service."""
    zone = TomatoProjectConnector("Zone_A")
    for _ in range(5):
        zone.collect_data(["ripe", "unripe", "mold"])
    return zone.summary()


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
