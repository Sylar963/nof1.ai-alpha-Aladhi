//! Thalex testnet WebSocket login credentials and RS512 signing.

use std::collections::HashMap;
use std::env::{self, VarError};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use ring::{rand::SystemRandom, signature};
use rustls::pki_types::{PrivateKeyDer, pem::PemObject as _};
use serde_json::{Value, json};
use thiserror::Error;

const MAX_PRIVATE_KEY_BYTES: usize = 16 * 1024;

#[derive(Debug, Error)]
pub(crate) enum ThalexAuthError {
    #[error("{0} must be set for Thalex testnet authentication")]
    MissingEnvironment(&'static str),
    #[error("{0} must contain valid UTF-8")]
    InvalidEnvironment(&'static str),
    #[error("THALEX_NETWORK must be test or testnet for Thalex authentication")]
    InvalidNetwork,
    #[error("could not read the Thalex private key file: {0}")]
    PrivateKeyIo(io::ErrorKind),
    #[error("the Thalex private key path must point to a regular file")]
    PrivateKeyNotFile,
    #[error("the Thalex private key file exceeds {MAX_PRIVATE_KEY_BYTES} bytes")]
    PrivateKeyTooLarge,
    #[error("expected an unencrypted RSA private key in PKCS#8 or PKCS#1 PEM format")]
    InvalidPrivateKey,
    #[error("the system clock is earlier than the Unix epoch")]
    InvalidClock,
    #[error("could not sign the Thalex login token")]
    SigningFailed,
}

/// RSA signing key and account settings for a Thalex testnet session.
pub(crate) struct ThalexCredentials {
    key_id: String,
    key_pair: signature::RsaKeyPair,
    account: Option<String>,
}

impl ThalexCredentials {
    /// Loads testnet settings from the process environment.
    pub(crate) fn from_env() -> Result<Self, ThalexAuthError> {
        Self::from_env_with_defaults(&HashMap::new())
    }

    /// Loads testnet settings with process variables taking precedence over supplied defaults.
    pub(crate) fn from_env_with_defaults(
        defaults: &HashMap<String, String>,
    ) -> Result<Self, ThalexAuthError> {
        validate_testnet_network(env_value("THALEX_NETWORK", defaults)?.as_deref())?;
        let key_id = env_value("THALEX_KEY_ID", defaults)?
            .ok_or(ThalexAuthError::MissingEnvironment("THALEX_KEY_ID"))?;
        let path = env_value("THALEX_PRIVATE_KEY_PATH", defaults)?.ok_or(
            ThalexAuthError::MissingEnvironment("THALEX_PRIVATE_KEY_PATH"),
        )?;
        let account = env_value("THALEX_ACCOUNT", defaults)?;
        let path = if let (Some(relative), Some(home)) = (path.strip_prefix("~/"), env::home_dir())
        {
            home.join(relative)
        } else {
            PathBuf::from(path)
        };
        let pem = read_private_key(&path)?;
        let key_pair = parse_private_key(&pem)?;
        Ok(Self {
            key_id,
            key_pair,
            account,
        })
    }

    /// Signs a fresh Thalex `public/login` request. This request contains a credential.
    pub(crate) fn login_request(&self, id: u64) -> Result<Value, ThalexAuthError> {
        self.login_request_at(id, SystemTime::now())
    }

    fn login_request_at(&self, id: u64, now: SystemTime) -> Result<Value, ThalexAuthError> {
        let issued_at = now
            .duration_since(UNIX_EPOCH)
            .map_err(|_| ThalexAuthError::InvalidClock)?
            .as_secs();
        let header = URL_SAFE_NO_PAD.encode(
            json!({"alg": "RS512", "typ": "JWT", "kid": self.key_id}).to_string(),
        );
        let claims = URL_SAFE_NO_PAD.encode(json!({"iat": issued_at}).to_string());
        let signing_input = format!("{header}.{claims}");

        let mut signature = vec![0; self.key_pair.public().modulus_len()];
        self.key_pair
            .sign(
                &signature::RSA_PKCS1_SHA512,
                &SystemRandom::new(),
                signing_input.as_bytes(),
                &mut signature,
            )
            .map_err(|_| ThalexAuthError::SigningFailed)?;
        let token = format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(signature));
        let mut params = json!({"token": token});
        if let Some(account) = &self.account {
            params["account"] = json!(account);
        }
        Ok(json!({"method": "public/login", "id": id, "params": params}))
    }
}

fn env_value(
    name: &'static str,
    defaults: &HashMap<String, String>,
) -> Result<Option<String>, ThalexAuthError> {
    let value = match env::var(name) {
        Ok(value) => Some(value),
        Err(VarError::NotPresent) => defaults.get(name).cloned(),
        Err(VarError::NotUnicode(_)) => return Err(ThalexAuthError::InvalidEnvironment(name)),
    };
    Ok(value.and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    }))
}

fn validate_testnet_network(network: Option<&str>) -> Result<(), ThalexAuthError> {
    if network.is_some_and(|value| {
        !value.eq_ignore_ascii_case("test") && !value.eq_ignore_ascii_case("testnet")
    }) {
        return Err(ThalexAuthError::InvalidNetwork);
    }
    Ok(())
}

fn read_private_key(path: &Path) -> Result<Vec<u8>, ThalexAuthError> {
    let metadata = fs::metadata(path).map_err(|error| ThalexAuthError::PrivateKeyIo(error.kind()))?;
    if !metadata.is_file() {
        return Err(ThalexAuthError::PrivateKeyNotFile);
    }
    let file = File::open(path).map_err(|error| ThalexAuthError::PrivateKeyIo(error.kind()))?;
    read_bounded_private_key(file)
}

fn read_bounded_private_key(reader: impl Read) -> Result<Vec<u8>, ThalexAuthError> {
    let mut pem = Vec::new();
    reader
        .take((MAX_PRIVATE_KEY_BYTES + 1) as u64)
        .read_to_end(&mut pem)
        .map_err(|error| ThalexAuthError::PrivateKeyIo(error.kind()))?;
    if pem.len() > MAX_PRIVATE_KEY_BYTES {
        return Err(ThalexAuthError::PrivateKeyTooLarge);
    }
    Ok(pem)
}

fn parse_private_key(pem: &[u8]) -> Result<signature::RsaKeyPair, ThalexAuthError> {
    let pem = pem.strip_prefix(b"\xef\xbb\xbf").unwrap_or(pem);
    let der = PrivateKeyDer::from_pem_slice(pem).map_err(|_| ThalexAuthError::InvalidPrivateKey)?;
    let key_pair = match der {
        PrivateKeyDer::Pkcs8(key) => signature::RsaKeyPair::from_pkcs8(key.secret_pkcs8_der()),
        PrivateKeyDer::Pkcs1(key) => signature::RsaKeyPair::from_der(key.secret_pkcs1_der()),
        _ => return Err(ThalexAuthError::InvalidPrivateKey),
    };
    key_pair.map_err(|_| ThalexAuthError::InvalidPrivateKey)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn testnet_network_aliases_are_accepted() {
        for network in [None, Some("test"), Some("TESTNET")] {
            assert!(validate_testnet_network(network).is_ok());
        }
    }

    #[test]
    fn production_and_unknown_networks_are_rejected() {
        for network in ["prod", "mainnet", "unknown"] {
            assert!(matches!(
                validate_testnet_network(Some(network)),
                Err(ThalexAuthError::InvalidNetwork)
            ));
        }
    }

    #[test]
    fn private_key_read_rejects_input_over_limit() {
        assert!(matches!(
            read_bounded_private_key(io::repeat(b'x')),
            Err(ThalexAuthError::PrivateKeyTooLarge)
        ));
    }

    #[test]
    fn malformed_pem_error_excludes_input() {
        let invalid_pem = b"-----BEGIN PRIVATE KEY-----\ninvalid-key-marker!\n-----END PRIVATE KEY-----\n";
        let error = parse_private_key(invalid_pem).unwrap_err();
        assert!(!error.to_string().contains("invalid-key-marker"));
        assert!(matches!(error, ThalexAuthError::InvalidPrivateKey));
    }
}
