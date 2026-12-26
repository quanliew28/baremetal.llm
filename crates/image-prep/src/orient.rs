//! The eight ways a picture can lie.

/// Named by what has to be done to the stored picture to show it upright; the
/// numbers are EXIF's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orientation {
    #[default]
    Normal,
    Mirrored,
    Turned180,
    /// Top and bottom swapped.
    Flipped,
    /// Mirrored along the diagonal from the top left.
    Transposed,
    /// A quarter turn clockwise.
    Turned90,
    /// Mirrored along the other diagonal.
    Transversed,
    /// A quarter turn anticlockwise.
    Turned270,
}

use Orientation::*;

/// In EXIF's order, 1 to 8.
const ALL: [Orientation; 8] = [
    Normal,
    Mirrored,
    Turned180,
    Flipped,
    Transposed,
    Turned90,
    Transversed,
    Turned270,
];

impl Orientation {
    pub fn from_exif(value: u16) -> Option<Orientation> {
        ALL.get(usize::from(value).checked_sub(1)?).copied()
    }

    /// Whether width and height change places.
    fn swaps(self) -> bool {
        matches!(self, Transposed | Turned90 | Transversed | Turned270)
    }

    /// The upright size of a stored `width` by `height`.
    pub fn size(self, width: usize, height: usize) -> (usize, usize) {
        if self.swaps() {
            (height, width)
        } else {
            (width, height)
        }
    }

    /// The stored pixel shown at `x`, `y` of the upright picture, which must
    /// be inside it.
    pub(crate) fn source(self, x: usize, y: usize, width: usize, height: usize) -> (usize, usize) {
        let (right, bottom) = (width - 1, height - 1);
        match self {
            Normal => (x, y),
            Mirrored => (right - x, y),
            Turned180 => (right - x, bottom - y),
            Flipped => (x, bottom - y),
            Transposed => (y, x),
            Turned90 => (y, bottom - x),
            Transversed => (right - y, bottom - x),
            Turned270 => (right - y, x),
        }
    }

    /// This, then a mirroring left to right of what is shown.
    pub fn then_mirrored(self) -> Orientation {
        match self {
            Normal => Mirrored,
            Mirrored => Normal,
            Turned180 => Flipped,
            Flipped => Turned180,
            Transposed => Turned90,
            Turned90 => Transposed,
            Transversed => Turned270,
            Turned270 => Transversed,
        }
    }

    /// This, then a quarter turn clockwise of what is shown.
    pub fn then_turned(self) -> Orientation {
        match self {
            Normal => Turned90,
            Turned90 => Turned180,
            Turned180 => Turned270,
            Turned270 => Normal,
            Mirrored => Transversed,
            Transversed => Flipped,
            Flipped => Transposed,
            Transposed => Mirrored,
        }
    }
}
