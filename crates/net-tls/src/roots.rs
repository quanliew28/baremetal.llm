use core::fmt;

use alloc::sync::Arc;
use rustls::pki_types::CertificateDer;
use rustls::RootCertStore;

use crate::Error;

/// The certificate authorities a connection trusts. Cheap to clone.
#[derive(Clone)]
pub struct Roots(pub(crate) Arc<RootCertStore>);

impl Roots {
    /// Mozilla's list, built into the image by `webpki-roots`.
    pub fn mozilla() -> Roots {
        let roots = webpki_roots::TLS_SERVER_ROOTS.to_vec();
        Roots(Arc::new(RootCertStore { roots }))
    }

    /// Only these DER certificates, for a private authority or a test.
    pub fn from_der(certificates: &[&[u8]]) -> Result<Roots, Error> {
        let mut store = RootCertStore::empty();
        for &der in certificates {
            store
                .add(CertificateDer::from(der))
                .map_err(|_| Error::BadRoot)?;
        }
        if store.is_empty() {
            return Err(Error::BadRoot);
        }
        Ok(Roots(Arc::new(store)))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for Roots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Roots({})", self.len())
    }
}
