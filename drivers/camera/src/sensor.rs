//! The four sensors: pins, buses and supplies. Supplies and voltages are the
//! phone's device tree's (`cam-sensor@0..3`); no file can change them.

/// A supply of a sensor, at its one voltage in millivolts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Supply {
    None,
    /// LDO n of the PM8008.
    Pm8008(u8, u16),
    /// A PM8150A LDO voted through RPMh. `keep`: shared, never voted off.
    Rpmh {
        name: &'static str,
        mv: u16,
        keep: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sensor {
    Wide,
    Front,
    Ultra,
    Macro,
}

#[derive(Debug)]
pub struct Desc {
    pub name: &'static str,
    /// The table's file name under `/camera/`.
    pub file: &'static str,
    /// 7-bit I2C address.
    pub slave: u8,
    pub id_at: u16,
    pub id: u16,
    pub sda: u8,
    pub scl: u8,
    pub reset: u8,
    /// camcc's `mclkN`, and the pin it comes out on.
    pub mclk: u8,
    pub mclk_pin: u8,
    pub vana: Supply,
    pub vdig: Supply,
    pub vio: Supply,
    pub custom1: Supply,
    pub csiphy: u8,
    /// Clockwise degrees to upright (DT `sensor-position-roll`).
    pub roll: u16,
}

const VIO: Supply = Supply::Rpmh {
    name: "ldoc5",
    mv: 1800,
    keep: false,
};

static DESCS: [Desc; 4] = [
    Desc {
        name: "wide (IMX582)",
        file: "imx582.tab",
        slave: 0x10,
        id_at: 0x0016,
        id: 0x0582,
        sda: 101,
        scl: 102,
        reset: 93,
        mclk: 0,
        mclk_pin: 94,
        vana: Supply::Pm8008(7, 2900),
        vdig: Supply::Pm8008(2, 1100),
        vio: VIO,
        custom1: Supply::Pm8008(6, 1800),
        csiphy: 1,
        roll: 90,
    },
    Desc {
        name: "front (S5K3T2)",
        file: "s5k3t2.tab",
        slave: 0x10,
        id_at: 0x0000,
        id: 0x3142,
        sda: 107,
        scl: 108,
        reset: 109,
        mclk: 3,
        mclk_pin: 97,
        vana: Supply::Pm8008(5, 2800),
        vdig: Supply::Pm8008(1, 1050),
        vio: VIO,
        custom1: Supply::None,
        csiphy: 4,
        roll: 270,
    },
    Desc {
        name: "ultra-wide (IMX355)",
        file: "imx355.tab",
        slave: 0x1a,
        id_at: 0x0016,
        id: 0x0355,
        sda: 105,
        scl: 106,
        reset: 78,
        mclk: 2,
        mclk_pin: 96,
        vana: Supply::Pm8008(3, 2700),
        vdig: Supply::Rpmh {
            name: "ldoc3",
            mv: 1200,
            keep: false,
        },
        vio: VIO,
        custom1: Supply::None,
        csiphy: 2,
        roll: 90,
    },
    Desc {
        name: "macro (S5K5E9)",
        file: "s5k5e9.tab",
        slave: 0x2d,
        id_at: 0x0000,
        id: 0x559b,
        sda: 103,
        scl: 104,
        reset: 92,
        mclk: 1,
        mclk_pin: 95,
        vana: Supply::Pm8008(4, 2800),
        // ldoc2 is the display's DVDD too.
        vdig: Supply::Rpmh {
            name: "ldoc2",
            mv: 1200,
            keep: true,
        },
        vio: VIO,
        custom1: Supply::None,
        csiphy: 0,
        roll: 90,
    },
];

impl Sensor {
    pub const ALL: [Sensor; 4] = [Sensor::Wide, Sensor::Front, Sensor::Ultra, Sensor::Macro];

    pub fn desc(self) -> &'static Desc {
        &DESCS[self as usize]
    }

    pub fn from_word(word: &str) -> Option<Sensor> {
        match word {
            "wide" => Some(Sensor::Wide),
            "front" => Some(Sensor::Front),
            "ultra" => Some(Sensor::Ultra),
            "macro" => Some(Sensor::Macro),
            _ => None,
        }
    }
}
