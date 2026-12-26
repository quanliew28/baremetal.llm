//! What the store falls back to when the active version is damaged.

mod common;

use app_host::manager::Manager;
use app_host::model::{AppId, Origin};
use common::*;
use persist::testing::MemStore;
use storage_api::FileStore;

#[test]
fn a_damaged_version_is_not_replaced_by_one_that_was_taken_back() {
    let mut files = MemStore::default();
    let id = AppId::new("counter").unwrap();
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        install(&mut m, &counter(1, ""));
        m.update(&id, &counter(2, ""), Origin::Model, "", ALL)
            .unwrap();
        m.update(&id, &counter(3, ""), Origin::Model, "", ALL)
            .unwrap();
        // Back from 3, which is now taken back, to 2; none is proven.
        assert_eq!(m.take_back(&id).unwrap(), 2);
    }
    for copy in ["apps/counter/v2.g0", "apps/counter/v2.g1"] {
        if files.size(copy).is_ok() {
            files.write_atomic(copy, b"not a record").unwrap();
        }
    }
    let m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.manifest(&id).unwrap().active, 1);
}
